import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
import sys
import os

# 添加当前目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 导入前序模块
from model.text_encoder import BertTextEncoder
from model.image_encoder import ImageEncoder
from model.fusion_models import EarlyFusion, LateFusion, CLIPFusion
from data_process.batch_processor import BatchDataProcessor

class AblationTester:
    def __init__(self, 
                 cache_dir='project5/cache/',
                 device=None):
        """
        消融实验器（对比单模态/多模态性能）
        :param cache_dir: 缓存数据目录
        :param device: 运行设备
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.cache_dir = cache_dir
        
        # 加载缓存数据（仅用验证集做消融实验）
        self.batch_processor = BatchDataProcessor(cache_dir=cache_dir)
        self.val_data = self.batch_processor.load_cached_data('val')
        
        # 标签编码器
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(['positive', 'neutral', 'negative'])
        
        # 初始化单模态编码器
        self.text_encoder = BertTextEncoder(freeze_bert=True, device=self.device)
        self.image_encoder = ImageEncoder(encoder_type='resnet50', freeze_encoder=True, device=self.device)
        
        # 消融实验结果存储
        self.results = []

    def _single_modal_evaluate(self, modal_type='text'):
        """
        单模态评估（仅文本/仅图像）
        :param modal_type: 'text'/'image'
        :return: 准确率、F1-score
        """
        all_preds = []
        all_labels = []
        
        # 单模态分类头（与晚期融合的分类头一致）
        # 先初始化融合模型以获取分类器
        fusion_model = LateFusion(device=self.device)
        if modal_type == 'text':
            classifier = fusion_model.text_classifier.to(self.device)
        else:
            classifier = fusion_model.image_classifier.to(self.device)
        
        classifier.eval()
        with torch.no_grad():
            for sample in tqdm(self.val_data, desc=f"评估仅{modal_type}模态"):
                # 提取特征
                if modal_type == 'text':
                    text_data = {
                        'input_ids': sample['text_input_ids'],
                        'attention_mask': sample['text_attention_mask']
                    }
                    feat = self.text_encoder.extract_single_feature(text_data)
                else:
                    feat = self.image_encoder.extract_single_feature(sample['image_data'])
                
                if feat is None:
                    continue
                
                # 预测
                feat_tensor = torch.tensor(feat, dtype=torch.float32).to(self.device).unsqueeze(0)
                logits = classifier(feat_tensor)
                pred = torch.argmax(logits, dim=1).cpu().numpy()[0]
                label = self.label_encoder.transform([sample['tag']])[0]
                
                all_preds.append(pred)
                all_labels.append(label)
        
        # 计算指标
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        return acc, f1

    def _multimodal_evaluate(self, fusion_type='early'):
        """
        多模态评估（不同融合策略）
        :param fusion_type: 'early'/'late'/'clip'
        :return: 准确率、F1-score
        """
        all_preds = []
        all_labels = []
        
        # 初始化融合模型
        fusion_model = self._get_fusion_model(fusion_type)
        fusion_model.eval()
        
        with torch.no_grad():
            for sample in tqdm(self.val_data, desc=f"评估{fusion_type}融合"):
                # 提取特征
                text_data = {
                    'input_ids': sample['text_input_ids'],
                    'attention_mask': sample['text_attention_mask']
                }
                text_feat = self.text_encoder.extract_single_feature(text_data)
                image_feat = self.image_encoder.extract_single_feature(sample['image_data'])
                
                if text_feat is None or image_feat is None:
                    continue
                
                # 扩展batch维度并转换为torch tensor
                text_feat = np.expand_dims(text_feat, 0)
                image_feat = np.expand_dims(image_feat, 0)
                text_feat_tensor = torch.tensor(text_feat, dtype=torch.float32)
                image_feat_tensor = torch.tensor(image_feat, dtype=torch.float32)
                
                # 预测
                probs = fusion_model(text_feat_tensor, image_feat_tensor)
                pred = torch.argmax(probs, dim=1).cpu().numpy()[0]
                label = self.label_encoder.transform([sample['tag']])[0]
                
                all_preds.append(pred)
                all_labels.append(label)
        
        # 计算指标
        acc = accuracy_score(all_labels, all_preds)
        f1 = f1_score(all_labels, all_preds, average='weighted')
        return acc, f1

    def _get_fusion_model(self, fusion_type):
        """获取融合模型实例"""
        if fusion_type == 'early':
            return EarlyFusion(device=self.device)
        elif fusion_type == 'late':
            return LateFusion(device=self.device)
        elif fusion_type == 'clip':
            return CLIPFusion(device=self.device)
        else:
            raise ValueError("fusion_type 仅支持 'early'/'late'/'clip'")

    def run_ablation(self):
        """运行完整消融实验"""
        print("\n=== 开始消融实验 ===")
        
        # 1. 仅文本模态
        text_acc, text_f1 = self._single_modal_evaluate('text')
        self.results.append({
            '模型类型': '仅文本',
            '准确率': text_acc,
            '加权F1-score': text_f1
        })
        print(f"仅文本模态 → 准确率：{text_acc:.4f}，F1-score：{text_f1:.4f}")
        
        # 2. 仅图像模态
        image_acc, image_f1 = self._single_modal_evaluate('image')
        self.results.append({
            '模型类型': '仅图像',
            '准确率': image_acc,
            '加权F1-score': image_f1
        })
        print(f"仅图像模态 → 准确率：{image_acc:.4f}，F1-score：{image_f1:.4f}")
        
        # 3. 早期融合
        early_acc, early_f1 = self._multimodal_evaluate('early')
        self.results.append({
            '模型类型': '早期融合',
            '准确率': early_acc,
            '加权F1-score': early_f1
        })
        print(f"早期融合 → 准确率：{early_acc:.4f}，F1-score：{early_f1:.4f}")
        
        # 4. 晚期融合
        late_acc, late_f1 = self._multimodal_evaluate('late')
        self.results.append({
            '模型类型': '晚期融合',
            '准确率': late_acc,
            '加权F1-score': late_f1
        })
        print(f"晚期融合 → 准确率：{late_acc:.4f}，F1-score：{late_f1:.4f}")
        
        # 5. CLIP融合
        clip_acc, clip_f1 = self._multimodal_evaluate('clip')
        self.results.append({
            '模型类型': 'CLIP融合',
            '准确率': clip_acc,
            '加权F1-score': clip_f1
        })
        print(f"CLIP融合 → 准确率：{clip_acc:.4f}，F1-score：{clip_f1:.4f}")
        
        # 保存消融实验结果
        self._save_results()
        return self.results

    def _save_results(self):
        """保存消融实验结果为CSV"""
        df = pd.DataFrame(self.results)
        # 获取上级目录作为项目根目录
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        save_path = os.path.join(project_root, 'ablation_results.csv')
        df.to_csv(save_path, index=False, encoding='utf-8-sig')
        print(f"\n消融实验结果已保存至：{save_path}")
        print("\n消融实验结果汇总：")
        print(df)

# 测试代码
if __name__ == "__main__":
    # 获取项目根目录
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cache_dir = os.path.join(project_root, 'cache')
    
    ablation_tester = AblationTester(cache_dir=cache_dir)
    ablation_tester.run_ablation()
