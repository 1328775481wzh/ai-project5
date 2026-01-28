import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report
from sklearn.preprocessing import LabelEncoder

# 导入前序模块
from model.fusion_models import get_fusion_model
from data_process.batch_processor import BatchDataProcessor

class ModelValidator:
    def __init__(self, 
                 model_path='project5/saved_models/best_model_EarlyFusion.pth',
                 fusion_type='early',
                 cache_dir='project5/cache/',
                 device=None):
        """
        模型验证器初始化
        :param model_path: 训练好的模型路径
        :param fusion_type: 融合策略（与模型匹配）
        :param cache_dir: 缓存数据目录
        :param device: 运行设备
        """
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_path = model_path
        self.cache_dir = cache_dir
        
        # 加载缓存的验证数据
        self.batch_processor = BatchDataProcessor(cache_dir=cache_dir)
        self.val_data = self.batch_processor.load_cached_data('val')
        
        # 初始化融合模型并加载权重
        self.fusion_model = get_fusion_model(fusion_type=fusion_type, device=self.device)
        self._load_model_weights()
        
        # 标签编码器
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(['positive', 'neutral', 'negative'])

    def _load_model_weights(self):
        """加载训练好的模型权重"""
        checkpoint = torch.load(self.model_path, map_location=self.device)
        self.fusion_model.load_state_dict(checkpoint['model_state_dict'])
        self.best_val_acc = checkpoint['best_val_acc']
        print(f"模型加载完成！最优验证准确率：{self.best_val_acc:.4f}")

    def evaluate(self, save_report=True, save_cm=True):
        """
        完整评估（准确率、混淆矩阵、F1-score、分类报告）
        :param save_report: 是否保存分类报告
        :param save_cm: 是否保存混淆矩阵图
        :return: 评估指标字典
        """
        self.fusion_model.eval()
        
        # 存储所有预测和真实标签
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for sample in self.val_data:
                # 提取单样本特征
                text_data = {
                    'input_ids': sample['text_input_ids'],
                    'attention_mask': sample['text_attention_mask']
                }
                from model.text_encoder import BertTextEncoder
                from model.image_encoder import ImageEncoder
                text_encoder = BertTextEncoder(device=self.device)
                image_encoder = ImageEncoder(device=self.device)
                
                text_feat = text_encoder.extract_single_feature(text_data)
                image_feat = image_encoder.extract_single_feature(sample['image_data'])
                
                if text_feat is None or image_feat is None:
                    continue
                
                # 扩展batch维度
                text_feat = np.expand_dims(text_feat, 0)
                image_feat = np.expand_dims(image_feat, 0)
                
                # 预测
                probs = self.fusion_model(text_feat, image_feat)
                pred = torch.argmax(probs, dim=1).cpu().numpy()[0]
                label = self.label_encoder.transform([sample['tag']])[0]
                
                all_preds.append(pred)
                all_labels.append(label)
        
        # 计算评估指标
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # 准确率
        acc = accuracy_score(all_labels, all_preds)
        # 加权F1-score（适配三分类）
        f1 = f1_score(all_labels, all_preds, average='weighted')
        # 混淆矩阵
        cm = confusion_matrix(all_labels, all_preds)
        # 分类报告
        report = classification_report(
            all_labels, 
            all_preds, 
            target_names=self.label_encoder.classes_,
            digits=4
        )
        
        # 打印评估结果
        print("\n=== 验证集评估报告 ===")
        print(f"准确率（Accuracy）：{acc:.4f}")
        print(f"加权F1-score：{f1:.4f}")
        print("\n分类报告：")
        print(report)
        print("\n混淆矩阵：")
        print(cm)
        
        # 保存分类报告
        if save_report:
            report_path = 'project5/evaluation_report.txt'
            with open(report_path, 'w', encoding='utf-8') as f:
                f.write(f"最优验证准确率：{self.best_val_acc:.4f}\n")
                f.write(f"最终评估准确率：{acc:.4f}\n")
                f.write(f"加权F1-score：{f1:.4f}\n")
                f.write("\n分类报告：\n")
                f.write(report)
                f.write("\n混淆矩阵：\n")
                f.write(str(cm))
            print(f"\n评估报告已保存至：{report_path}")
        
        # 绘制并保存混淆矩阵
        if save_cm:
            plt.figure(figsize=(8, 6))
            sns.heatmap(
                cm, 
                annot=True, 
                fmt='d', 
                cmap='Blues',
                xticklabels=self.label_encoder.classes_,
                yticklabels=self.label_encoder.classes_
            )
            plt.xlabel('预测标签')
            plt.ylabel('真实标签')
            plt.title('验证集混淆矩阵')
            plt.tight_layout()
            cm_path = 'project5/confusion_matrix.png'
            plt.savefig(cm_path)
            print(f"混淆矩阵图已保存至：{cm_path}")
        
        # 返回评估指标
        metrics = {
            'accuracy': acc,
            'f1_score': f1,
            'confusion_matrix': cm,
            'classification_report': report
        }
        return metrics

# 测试代码
if __name__ == "__main__":
    # 初始化验证器（匹配训练时的融合策略）
    validator = ModelValidator(
        model_path='project5/saved_models/best_model_EarlyFusion.pth',
        fusion_type='early'
    )
    # 执行评估
    validator.evaluate(save_report=True, save_cm=True)
