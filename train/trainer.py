import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from tqdm import tqdm
from torch.optim.lr_scheduler import StepLR
from sklearn.preprocessing import LabelEncoder

# 添加路径以支持导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ========== 导入config和utils模块 ==========
from config.config import TRAIN_CONFIG, MODEL_CONFIG, RESULT_DIR, CACHE_DIR
from utils.logger import logger
from utils.result_saver import save_test_predictions

# 导入前序模块
from model.text_encoder import BertTextEncoder
from model.image_encoder import ImageEncoder
from model.fusion_models import get_fusion_model
from data_process.batch_processor import BatchDataProcessor

class ModelTrainer:
    def __init__(self, 
                 fusion_type='early',  # 融合策略：early/late/clip
                 encoder_type='resnet50',  # 图像编码器：resnet50/clip
                 batch_size=None,      # 从配置读取，支持自定义覆盖
                 lr=None,
                 epochs=None,
                 patience=None,        # 早停耐心值
                 step_size=None,       # 学习率衰减步长
                 gamma=None,           # 学习率衰减系数
                 cache_dir=None,
                 model_save_dir=None,
                 device=None):
        """
        模型训练器初始化（对接config配置，支持自定义覆盖）
        :param fusion_type: 融合策略
        :param encoder_type: 图像编码器类型
        :param batch_size: 批次大小（默认从TRAIN_CONFIG读取）
        :param lr: 初始学习率（默认从TRAIN_CONFIG读取）
        :param epochs: 训练轮数（默认从TRAIN_CONFIG读取）
        :param patience: 早停耐心值（默认从TRAIN_CONFIG读取）
        :param step_size: 学习率衰减步长（默认从TRAIN_CONFIG读取）
        :param gamma: 学习率衰减系数（默认从TRAIN_CONFIG读取）
        :param cache_dir: 缓存数据目录（默认从TRAIN_CONFIG读取）
        :param model_save_dir: 模型保存目录（默认使用RESULT_DIR）
        :param device: 运行设备（默认自动检测，优先DirectML）
        """
        # 设备配置（优先自定义，其次自动检测DirectML/CPU）
        if device:
            self.device = device
        else:
            self.device = torch.device('dml') if torch.backends.dml.is_available() else torch.device('cpu')
            # 兼容原有config配置
            if TRAIN_CONFIG.get("device"):
                self.device = torch.device(TRAIN_CONFIG["device"])
        logger.info(f"训练设备：{self.device}")
        
        # 超参数配置（优先自定义，其次从config读取）
        self.batch_size = batch_size if batch_size else TRAIN_CONFIG.get("batch_size", 16)
        self.lr = lr if lr else TRAIN_CONFIG.get("lr", 1e-4)
        self.epochs = epochs if epochs else TRAIN_CONFIG.get("epochs", 20)
        self.patience = patience if patience else TRAIN_CONFIG.get("patience", 5)
        self.step_size = step_size if step_size else TRAIN_CONFIG.get("step_size", 5)
        self.gamma = gamma if gamma else TRAIN_CONFIG.get("gamma", 0.8)
        
        # 路径配置（优先自定义，其次从config读取）
        self.cache_dir = cache_dir if cache_dir else TRAIN_CONFIG.get("cache_dir", CACHE_DIR)
        self.model_save_dir = model_save_dir if model_save_dir else RESULT_DIR
        os.makedirs(self.model_save_dir, exist_ok=True)
        logger.info(f"模型保存目录：{self.model_save_dir}")
        
        # 标签编码（positive/neutral/negative → 0/1/2）
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(['positive', 'neutral', 'negative'])
        
        # 融合策略+编码器类型（用于区分模型保存名）
        self.fusion_type = fusion_type
        self.encoder_type = encoder_type
        
        self.use_cached_features = self._try_load_cached_features()
        
        if not self.use_cached_features:
            # 加载缓存数据（仅使用txt指定的guid，过滤冗余）
            logger.info("开始加载缓存数据（仅包含train.txt指定的guid）...")
            self.batch_processor = BatchDataProcessor(cache_dir=self.cache_dir)
            self.train_data = self.batch_processor.load_cached_data('train')
            self.val_data = self.batch_processor.load_cached_data('val')
            logger.info(f"缓存数据加载完成 | 训练样本数：{len(self.train_data)} | 验证样本数：{len(self.val_data)}")
        else:
            self.train_data = None  # 使用特征缓存，不需要原始数据
            self.val_data = None
        
        # 初始化编码器和融合模型
        self._init_models()
        
        class_weights = None
        if TRAIN_CONFIG.get("use_class_weights", False) and self.use_cached_features:
            # 计算每个类别的权重（反比例）
            unique, counts = np.unique(self.train_labels, return_counts=True)
            class_weights = len(self.train_labels) / (len(unique) * counts)
            class_weights = torch.tensor(class_weights, dtype=torch.float32).to(self.device)
            logger.info(f" 类别权重已计算：{class_weights.cpu().numpy()}")
        
        # 损失函数（支持类别权重）
        self.criterion = nn.CrossEntropyLoss(weight=class_weights).to(self.device)
        
        freeze_bert = TRAIN_CONFIG.get("freeze_bert", False)
        freeze_encoder = TRAIN_CONFIG.get("freeze_encoder", False)
        
        if freeze_bert and freeze_encoder:
            # 加速模式：只训练融合层和对齐层（参数少）
            trainable_params = list(self.text_encoder.align_layer.parameters()) + \
                             list(self.image_encoder.align_layer.parameters()) + \
                             list(self.fusion_model.parameters())
            logger.info("加速模式激活：仅训练融合层，跳过预训练权重")
            self.optimizer = optim.AdamW(trainable_params, lr=self.lr, weight_decay=1e-5)
        else:
            # 精度模式：使用差分学习率微调
            encoder_lr = TRAIN_CONFIG.get("encoder_lr", 1e-5)
            
            # 编码器参数组（较小学习率）
            encoder_params = list(self.text_encoder.bert_model.parameters()) + \
                           list(self.image_encoder.encoder.parameters())
            
            # 其他参数组（正常学习率）
            other_params = list(self.text_encoder.align_layer.parameters()) + \
                          list(self.image_encoder.align_layer.parameters()) + \
                          list(self.fusion_model.parameters())
            
            param_groups = [
                {'params': encoder_params, 'lr': encoder_lr, 'weight_decay': 1e-5},
                {'params': other_params, 'lr': self.lr, 'weight_decay': 1e-5}
            ]
            
            logger.info(f" 精度模式激活：差分学习率微调")
            logger.info(f"   - 编码器学习率：{encoder_lr} (微调模式)")
            logger.info(f"   - 融合层学习率：{self.lr} (训练模式)")
            self.optimizer = optim.AdamW(param_groups)
        
        self.scheduler = StepLR(self.optimizer, step_size=self.step_size, gamma=self.gamma)
        
        # 早停相关
        self.best_val_acc = 0.0
        self.early_stop_counter = 0
        
        # 模型保存路径（按融合策略区分）
        self.model_save_path = os.path.join(
            self.model_save_dir,
            f"{self.fusion_type}_{self.encoder_type}_best_model.pth"
        )

    def _try_load_cached_features(self):
        """
        尝试加载预计算的特征缓存
        如果缓存存在，直接使用特征而不需要实时计算
        :return: 是否成功加载缓存（True=加载成功，False=缓存不存在）
        """
        train_cache_file = os.path.join(self.cache_dir, "features_train_cached.npz")
        val_cache_file = os.path.join(self.cache_dir, "features_val_cached.npz")
        
        if os.path.exists(train_cache_file) and os.path.exists(val_cache_file):
            try:
                logger.info(" 检测到预计算特征缓存，加载中...")
                
                # 加载训练集特征
                train_data = np.load(train_cache_file, allow_pickle=True)
                self.train_text_features = train_data['text_features']
                self.train_image_features = train_data['image_features']
                self.train_labels = train_data['labels']
                
                # 加载验证集特征
                val_data = np.load(val_cache_file, allow_pickle=True)
                self.val_text_features = val_data['text_features']
                self.val_image_features = val_data['image_features']
                self.val_labels = val_data['labels']
                
                logger.info(f" 特征缓存加载完成！")
                logger.info(f"  - 训练集：{self.train_text_features.shape[0]} 样本")
                logger.info(f"  - 验证集：{self.val_text_features.shape[0]} 样本")
                logger.info(f"  -  加速效果：每个epoch只需 1-2 分钟（vs原来的 2-3 分钟）")
                
                return True
            except Exception as e:
                logger.warning(f"  特征缓存加载失败，将使用原始数据: {e}")
                return False
        else:
            logger.info(f" 未找到预计算特征缓存")
            logger.info(f"   建议运行：python data_process/extract_features.py")
            return False

    def _init_models(self):
        """初始化单模态编码器和融合模型"""
        # 文本编码器（根据config配置是否冻结）
        freeze_bert = TRAIN_CONFIG.get("freeze_bert", True)
        self.text_encoder = BertTextEncoder(freeze_bert=freeze_bert, device=self.device)
        
        # 图像编码器（根据config配置是否冻结）
        freeze_encoder = TRAIN_CONFIG.get("freeze_encoder", True)
        self.image_encoder = ImageEncoder(
            encoder_type=self.encoder_type, 
            freeze_encoder=freeze_encoder, 
            device=self.device
        )
        
        # 融合模型（指定设备）
        self.fusion_model = get_fusion_model(
            fusion_type=self.fusion_type,
            device=self.device
        )
        
        freeze_status = "已冻结（加速模式）" if freeze_bert and freeze_encoder else " 已解冻（精度优先模式）"
        logger.info(f"模型初始化完成 | 融合策略：{self.fusion_model.__class__.__name__} | 图像编码器：{self.encoder_type}")
        logger.info(f"预训练权重状态：{freeze_status}")
        if not freeze_bert and not freeze_encoder:
            logger.info(f" 精度模式激活：将使用微调进行权重更新，训练时间会增加")

    def _prepare_batch(self, batch_data, batch_indices=None, use_cached=False):
        """
        准备批次数据（支持特征缓存）
        :param batch_data: 批次数据（原始数据或索引）
        :param batch_indices: 批次样本在完整数据集中的索引（使用缓存时需要）
        :param use_cached: 是否使用缓存特征
        :return: (text_feats, image_feats, labels)
        """
        if use_cached and batch_indices is not None:
            # 直接从缓存读取特征（极快）
            text_feats = batch_data['text_features'][batch_indices]
            image_feats = batch_data['image_features'][batch_indices]
            labels = batch_data['labels'][batch_indices]
            
            # 转换为tensor并移至设备
            text_feats = torch.tensor(text_feats, dtype=torch.float32).to(self.device)
            image_feats = torch.tensor(image_feats, dtype=torch.float32).to(self.device)
            return text_feats, image_feats, labels
        else:
            # 原始模式：实时计算特征
            text_feats = []
            image_feats = []
            labels = []
            
            for sample in batch_data:
                # 提取文本特征
                text_data = {
                    'input_ids': sample['text_input_ids'],
                    'attention_mask': sample['text_attention_mask']
                }
                text_feat = self.text_encoder.extract_single_feature(text_data)
                # 提取图像特征
                image_feat = self.image_encoder.extract_single_feature(sample['image_data'])
                
                if text_feat is not None and image_feat is not None:
                    text_feats.append(text_feat)
                    image_feats.append(image_feat)
                    # 标签编码
                    labels.append(self.label_encoder.transform([sample['tag']])[0])
            
            # 转换为tensor并移至设备
            text_feats = torch.tensor(np.array(text_feats), dtype=torch.float32).to(self.device)
            image_feats = torch.tensor(np.array(image_feats), dtype=torch.float32).to(self.device)
            labels = np.array(labels)
            
            return text_feats, image_feats, labels

    def _train_one_epoch(self, epoch):
        """单轮训练"""
        self.fusion_model.train()
        total_loss = 0.0
        total_samples = 0
        
        if self.use_cached_features:
            #  使用缓存特征模式
            num_samples = len(self.train_labels)
            indices = np.arange(num_samples)
            np.random.shuffle(indices)
            num_batches = (num_samples + self.batch_size - 1) // self.batch_size
            
            with tqdm(total=num_batches, desc=f"Epoch {epoch+1}/{self.epochs}") as pbar:
                for i in range(num_batches):
                    start_idx = i * self.batch_size
                    end_idx = min((i + 1) * self.batch_size, num_samples)
                    batch_indices = indices[start_idx:end_idx]
                    
                    # 从缓存读取批次特征
                    cached_data = {
                        'text_features': self.train_text_features,
                        'image_features': self.train_image_features,
                        'labels': self.train_labels
                    }
                    text_feats, image_feats, labels = self._prepare_batch(
                        cached_data, batch_indices, use_cached=True
                    )
                    
                    # 前向传播
                    self.optimizer.zero_grad()
                    probs = self.fusion_model(text_feats, image_feats)
                    labels_tensor = torch.tensor(labels, dtype=torch.long).to(self.device)
                    
                    # 计算损失
                    loss = self.criterion(probs, labels_tensor)
                    loss.backward()
                    self.optimizer.step()
                    
                    # 统计
                    total_loss += loss.item() * len(labels)
                    total_samples += len(labels)
                    pbar.set_postfix({'loss': f"{total_loss/total_samples:.4f}"})
                    pbar.update(1)
        else:
            # 原始模式：实时计算特征
            np.random.shuffle(self.train_data)
            num_batches = len(self.train_data) // self.batch_size + 1
            
            with tqdm(total=num_batches, desc=f"Epoch {epoch+1}/{self.epochs}") as pbar:
                for i in range(num_batches):
                    # 取批次数据
                    start_idx = i * self.batch_size
                    end_idx = min((i+1)*self.batch_size, len(self.train_data))
                    batch_data = self.train_data[start_idx:end_idx]
                    
                    if len(batch_data) == 0:
                        continue
                    
                    # 准备批次数据
                    text_feats, image_feats, labels = self._prepare_batch(batch_data)
                    if len(labels) == 0:
                        pbar.update(1)
                        continue
                    
                    # 前向传播
                    self.optimizer.zero_grad()
                    probs = self.fusion_model(text_feats, image_feats)
                    labels_tensor = torch.tensor(labels, dtype=torch.long).to(self.device)
                    
                    # 计算损失
                    loss = self.criterion(probs, labels_tensor)
                    # 反向传播
                    loss.backward()
                    self.optimizer.step()
                    
                    # 统计
                    total_loss += loss.item() * len(labels)
                    total_samples += len(labels)
                    pbar.set_postfix({'loss': f"{total_loss/total_samples:.4f}"})
                    pbar.update(1)
        
        # 学习率衰减
        self.scheduler.step()
        
        avg_loss = total_loss / total_samples
        logger.info(f"Epoch {epoch+1} 训练完成 | 平均损失：{avg_loss:.4f} | 当前学习率：{self.scheduler.get_last_lr()[0]:.6f}")
        return avg_loss

    def _validate(self):
        """验证集评估（返回准确率、F1、精确率、召回率）"""
        self.fusion_model.eval()
        correct = 0
        total = 0
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            if self.use_cached_features:
                # 使用缓存特征模式
                num_samples = len(self.val_labels)
                num_batches = (num_samples + self.batch_size - 1) // self.batch_size
                
                for i in range(num_batches):
                    start_idx = i * self.batch_size
                    end_idx = min((i + 1) * self.batch_size, num_samples)
                    batch_indices = np.arange(start_idx, end_idx)
                    
                    # 从缓存读取批次特征
                    cached_data = {
                        'text_features': self.val_text_features,
                        'image_features': self.val_image_features,
                        'labels': self.val_labels
                    }
                    text_feats, image_feats, labels = self._prepare_batch(
                        cached_data, batch_indices, use_cached=True
                    )
                    
                    # 前向传播
                    probs = self.fusion_model(text_feats, image_feats)
                    preds = torch.argmax(probs, dim=1).cpu().numpy()
                    
                    # 统计
                    all_preds.extend(preds)
                    all_labels.extend(labels)
                    correct += np.sum(preds == labels)
                    total += len(labels)
            else:
                # 原始模式：实时计算特征
                num_batches = len(self.val_data) // self.batch_size + 1
                for i in range(num_batches):
                    start_idx = i * self.batch_size
                    end_idx = min((i+1)*self.batch_size, len(self.val_data))
                    batch_data = self.val_data[start_idx:end_idx]
                    
                    if len(batch_data) == 0:
                        continue
                    
                    # 准备批次数据
                    text_feats, image_feats, labels = self._prepare_batch(batch_data)
                    if len(labels) == 0:
                        continue
                    
                    # 前向传播
                    probs = self.fusion_model(text_feats, image_feats)
                    preds = torch.argmax(probs, dim=1).cpu().numpy()
                    
                    # 统计
                    all_preds.extend(preds)
                    all_labels.extend(labels)
                    correct += np.sum(preds == labels)
                    total += len(labels)
        
        # 计算多分类评估指标
        from sklearn.metrics import f1_score, precision_score, recall_score
        val_acc = correct / total if total > 0 else 0.0
        val_f1 = f1_score(all_labels, all_preds, average='weighted') if total > 0 else 0.0
        val_precision = precision_score(all_labels, all_preds, average='weighted', zero_division=0) if total > 0 else 0.0
        val_recall = recall_score(all_labels, all_preds, average='weighted', zero_division=0) if total > 0 else 0.0
        
        logger.info(f"验证集评估 | 准确率：{val_acc:.4f} | F1值：{val_f1:.4f} | 精确率：{val_precision:.4f} | 召回率：{val_recall:.4f}")
        return {
            "accuracy": val_acc,
            "f1": val_f1,
            "precision": val_precision,
            "recall": val_recall
        }

    def train(self):
        """完整训练流程（含早停），返回最优验证指标"""
        logger.info(f"\n===== 开始训练【{self.fusion_type}】融合策略模型 =====")
        logger.info(f"融合策略：{self.fusion_model.__class__.__name__} | 图像编码器：{self.encoder_type}")
        logger.info(f"训练超参数 | 批次大小：{self.batch_size} | 学习率：{self.lr} | 训练轮数：{self.epochs}")
        
        best_metrics = {"accuracy": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
        
        for epoch in range(self.epochs):
            # 训练一轮
            train_loss = self._train_one_epoch(epoch)
            # 验证
            val_metrics = self._validate()
            
            # 保存最优模型（以F1值为核心指标）
            if val_metrics["f1"] > best_metrics["f1"]:
                best_metrics = val_metrics
                self.best_val_acc = val_metrics["accuracy"]
                self.early_stop_counter = 0
                # 保存模型
                torch.save({
                    'epoch': epoch,
                    'fusion_type': self.fusion_type,
                    'encoder_type': self.encoder_type,
                    'model_state_dict': self.fusion_model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'best_val_metrics': best_metrics,
                    'label_encoder_classes': self.label_encoder.classes_,
                    'device': str(self.device)
                }, self.model_save_path)
                logger.info(f"最优模型已保存至：{self.model_save_path}（F1值：{val_metrics['f1']:.4f}）")
            else:
                self.early_stop_counter += 1
                logger.info(f"早停计数器：{self.early_stop_counter}/{self.patience}")
                # 早停触发
                if self.early_stop_counter >= self.patience:
                    logger.info(f"早停触发！最优验证F1值：{best_metrics['f1']:.4f}")
                    break
        
        logger.info(f"\n===== 【{self.fusion_type}】模型训练完成 =====")
        logger.info(f"最终最优验证指标 | 准确率：{best_metrics['accuracy']:.4f} | F1值：{best_metrics['f1']:.4f}")
        return best_metrics, self.model_save_path