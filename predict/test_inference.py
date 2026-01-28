import os
import sys
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

# 添加路径以支持导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入配置和工具模块
from config.config import TRAIN_CONFIG, TEST_CONFIG, RESULT_DIR, CACHE_DIR, DATA_DIR, TEST_RESULT_PATH
from utils.logger import logger
from model.text_encoder import BertTextEncoder
from model.image_encoder import ImageEncoder
from model.fusion_models import get_fusion_model
from data_process.batch_processor import BatchDataProcessor
from data_process.test_guid_processor import TestDataProcessor

def calculate_metrics(labels, preds, num_classes=3):
    """
    计算多分类任务评估指标
    :param labels: 真实标签（数组，0/1/2）
    :param preds: 预测标签（数组，0/1/2）
    :param num_classes: 类别数（默认3）
    :return: 包含准确率、F1、精确率、召回率的字典
    """
    if len(labels) == 0 or len(preds) == 0:
        logger.warning("标签/预测结果为空，返回空指标")
        return {"accuracy": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
    
    metrics = {
        "accuracy": accuracy_score(labels, preds),
        "f1": f1_score(labels, preds, average='weighted', zero_division=0),
        "precision": precision_score(labels, preds, average='weighted', zero_division=0),
        "recall": recall_score(labels, preds, average='weighted', zero_division=0)
    }
    return metrics

class TestInferencer:
    def __init__(self, 
                 model_path=None,
                 fusion_type='early',
                 encoder_type='resnet50',
                 test_label_path=None,
                 data_dir=None,
                 cache_dir=None,
                 submit_save_path=None,
                 device=None,
                 is_evaluate=True):
        """
        整合版测试集推理器（支持两种模式）
        :param model_path: 最优模型权重路径
        :param fusion_type: 融合策略（early/late/clip）
        :param encoder_type: 图像编码器（resnet50/clip）
        :param test_label_path: 测试集标签文件路径（有标签：test.txt；无标签：test_without_label.txt）
        :param data_dir: 原始数据目录
        :param cache_dir: 特征缓存目录
        :param submit_save_path: 提交文件保存路径（无标签模式用）
        :param device: 运行设备（优先DirectML）
        :param is_evaluate: 是否为评估模式（True=有标签计算指标；False=无标签生成提交文件）
        """
        # 1. 设备配置（适配AMD DirectML + 兼容CUDA/CPU）
        if device:
            self.device = device
        else:
            self.device = torch.device('dml') if torch.backends.dml.is_available() else (
                torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
            )
        logger.info(f"推理设备：{self.device}")

        # 2. 路径配置（优先自定义，其次从config读取）
        self.fusion_type = fusion_type
        self.model_path = model_path if model_path else os.path.join(RESULT_DIR, f"{fusion_type}_best_model.pth")
        self.test_label_path = test_label_path if test_label_path else TRAIN_CONFIG.get("TEST_LABEL_PATH")
        self.data_dir = data_dir if data_dir else DATA_DIR
        self.cache_dir = cache_dir if cache_dir else CACHE_DIR
        # 为不同融合策略生成不同的提交文件，避免覆盖
        if submit_save_path:
            self.submit_save_path = submit_save_path
        else:
            # 生成格式：submit_early.csv、submit_late.csv、submit_clip.csv
            base_name = f"submit_{fusion_type}.csv"
            self.submit_save_path = os.path.join(RESULT_DIR, base_name)
        self.is_evaluate = is_evaluate  # 区分评估/提交模式

        # 3. 标签编码器（0→negative,1→neutral,2→positive）
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(['negative', 'neutral', 'positive'])

        # 4. 加载测试数据（区分有标签/无标签）
        self._load_test_data()

        # 5. 初始化模型并加载权重
        self._init_models(fusion_type, encoder_type)
        self._load_model_weights()

    def _load_test_data(self):
        """加载测试数据（兼容有标签/无标签）"""
        # 统一使用TestDataProcessor处理测试数据
        self.test_processor = TestDataProcessor(
            test_label_path=self.test_label_path,
            data_dir=self.data_dir,
            cache_dir=self.cache_dir
        )
        self.test_data = self.test_processor.load_cached_data('test')
        
        if self.is_evaluate:
            logger.info(f"加载有标签测试集 | 样本数：{len(self.test_data)}")
        else:
            logger.info(f"加载无标签测试集 | 样本数：{len(self.test_data)}")

    def _init_models(self, fusion_type, encoder_type):
        """初始化编码器和融合模型（与训练时一致）"""
        # 文本编码器（冻结权重，仅提取特征）
        self.text_encoder = BertTextEncoder(freeze_bert=True, device=self.device)
        # 图像编码器（冻结权重，仅提取特征）
        self.image_encoder = ImageEncoder(
            encoder_type=encoder_type,
            freeze_encoder=True,
            device=self.device
        )
        # 融合模型（适配设备）
        self.fusion_model = get_fusion_model(fusion_type=fusion_type, device=self.device)
        self.fusion_model.eval()  # 评估模式（禁用Dropout/BatchNorm）

    def _load_model_weights(self):
        """加载模型权重（兼容不同设备，避免DirectML device处理问题）"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"模型文件不存在：{self.model_path}")
        
        # 先加载到CPU，然后转移到目标设备（避免DirectML device处理bug）
        try:
            checkpoint = torch.load(self.model_path, map_location='cpu', weights_only=False)
        except Exception as e:
            logger.warning(f" 使用CPU加载失败，尝试直接加载：{e}")
            checkpoint = torch.load(self.model_path, weights_only=False)
        
        self.fusion_model.load_state_dict(checkpoint['model_state_dict'])
        
        # 将模型转移到目标设备
        self.fusion_model = self.fusion_model.to(self.device)
        
        logger.info(f"成功加载模型权重：{self.model_path}")

    def _predict_single_sample(self, sample):
        """预测单个样本（返回guid + 预测标签）"""
        guid = sample['guid']
        
        # 1. 提取文本特征
        text_data = {
            'input_ids': sample['text_input_ids'],
            'attention_mask': sample['text_attention_mask']
        }
        text_feat = self.text_encoder.extract_single_feature(text_data)
        
        # 2. 提取图像特征
        image_feat = self.image_encoder.extract_single_feature(sample['image_data'])
        
        # 3. 无效样本处理
        if text_feat is None or image_feat is None:
            logger.warning(f"样本{guid}特征提取失败，返回默认标签（neutral）")
            return guid, 1 if self.is_evaluate else 'neutral'  # 1=neutral（数字）/neutral（文本）
        
        # 4. 转换为tensor并扩展batch维度
        text_feat = torch.tensor(text_feat, dtype=torch.float32).to(self.device).unsqueeze(0)
        image_feat = torch.tensor(image_feat, dtype=torch.float32).to(self.device).unsqueeze(0)
        
        # 5. 模型推理（无梯度）
        with torch.no_grad():
            logits = self.fusion_model(text_feat, image_feat)
            pred_idx = torch.argmax(logits, dim=1).cpu().numpy()[0]
        
        # 6. 区分返回格式：评估模式返回数字标签，提交模式返回文本标签
        if self.is_evaluate:
            return guid, pred_idx
        else:
            return guid, self.label_encoder.inverse_transform([pred_idx])[0]

    def batch_predict(self):
        """
        批量预测（核心方法）
        - 评估模式：返回metrics（包含accuracy/f1等）
        - 提交模式：生成submit.csv，返回预测结果字典
        """
        all_results = []  # 存储有效的预测结果：(guid, pred, label or None)
        
        logger.info(f"\n===== 开始{'评估' if self.is_evaluate else '提交'}模式批量预测 =====")
        for sample in tqdm(self.test_data, desc="预测进度"):
            guid, pred = self._predict_single_sample(sample)
            
            if self.is_evaluate:
                # 评估模式：尝试获取真实标签
                tag = sample.get('tag', None)
                if tag is not None and pd.notna(tag):
                    try:
                        true_label = self.label_encoder.transform([str(tag)])[0]
                        all_results.append((guid, pred, true_label))
                    except (ValueError, TypeError):
                        logger.debug(f"样本{guid}的标签'{tag}'无效，跳过")
                        continue
                else:
                    logger.debug(f"样本{guid}的标签缺失，跳过")
                    continue
            else:
                # 提交模式：保存所有预测结果
                all_results.append((guid, pred, None))
        
        # 处理结果
        if len(all_results) == 0:
            logger.warning("  无有效样本，返回空结果")
            if self.is_evaluate:
                return {"accuracy": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
            else:
                return {}
        
        # 解包结果
        guids, preds, labels = zip(*all_results) if len(all_results) > 0 else ([], [], [])
        all_guids = list(guids)
        all_preds = list(preds)
        all_labels = [l for l in labels if l is not None]
        
        # 计算评估指标
        if self.is_evaluate:
            if len(all_labels) > 0 and len(all_preds) > 0:
                # 确保长度一致
                min_len = min(len(all_labels), len(all_preds))
                all_labels = all_labels[:min_len]
                all_preds = all_preds[:min_len]
                
                metrics = calculate_metrics(labels=all_labels, preds=all_preds, num_classes=3)
                logger.info(f"\n===== 评估结果 =====")
                logger.info(f"准确率: {metrics['accuracy']:.4f}")
                logger.info(f"F1值: {metrics['f1']:.4f}")
                logger.info(f"精确率: {metrics['precision']:.4f}")
                logger.info(f"召回率: {metrics['recall']:.4f}")
                return metrics
            else:
                logger.warning("  无有效标签样本，返回空指标")
                return {"accuracy": 0.0, "f1": 0.0, "precision": 0.0, "recall": 0.0}
        else:
            # 提交模式：生成submit.csv
            pred_results = dict(zip(all_guids, all_preds))
            self._generate_submit_file(pred_results)
            # 校验提交文件
            self._validate_submit_file()
            logger.info(f"\n===== 提交文件生成完成 =====")
            logger.info(f"保存路径：{self.submit_save_path}")
            logger.info(f"预测标签分布：\n{pd.Series(all_preds).value_counts()}")
            return pred_results

    def _generate_submit_file(self, pred_results):
        """生成符合要求的submit.csv（无标签模式）"""
        # 加载原始无标签文件，保持guid顺序
        original_df = pd.read_csv(self.test_label_path)
        # 填充预测标签（未匹配到的样本填neutral）
        original_df['tag'] = original_df['guid'].apply(lambda x: pred_results.get(x, 'neutral'))
        # 保存文件（UTF-8编码，无索引）
        original_df.to_csv(self.submit_save_path, index=False, encoding='utf-8')

    def _validate_submit_file(self):
        """校验提交文件格式"""
        submit_df = pd.read_csv(self.submit_save_path)
        # 校验列名
        assert list(submit_df.columns) == ['guid', 'tag'], "提交文件列名必须为[guid, tag]"
        # 校验标签范围
        valid_tags = {'negative', 'neutral', 'positive'}
        invalid_rows = submit_df[~submit_df['tag'].isin(valid_tags)]
        if len(invalid_rows) > 0:
            logger.warning(f"发现{len(invalid_rows)}行无效标签，已替换为neutral")
            submit_df.loc[~submit_df['tag'].isin(valid_tags), 'tag'] = 'neutral'
            submit_df.to_csv(self.submit_save_path, index=False, encoding='utf-8')
        # 校验行数匹配
        original_df = pd.read_csv(self.test_label_path)
        assert len(submit_df) == len(original_df), f"行数不匹配：原始{len(original_df)}行，当前{len(submit_df)}行"
        logger.info(" 提交文件格式校验通过")

# -------------------------- 测试代码 --------------------------
if __name__ == "__main__":
    # 示例1：评估模式（有标签测试集，计算指标）
    evaluator = TestInferencer(
        model_path="./saved_models/early_best_model.pth",
        fusion_type='early',
        encoder_type='resnet50',
        is_evaluate=True
    )
    metrics = evaluator.batch_predict()  # 返回包含accuracy/f1的字典

