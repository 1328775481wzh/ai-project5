import torch
import torch.nn as nn
from transformers import BertModel, BertConfig
import numpy as np

class BertTextEncoder(nn.Module):
    def __init__(self, 
                 bert_model_name='bert-base-uncased',
                 output_dim=768,  # BERT-base默认输出维度
                 align_dim=1024,  # 特征对齐目标维度（适配融合模块）
                 freeze_bert=True,  # 是否冻结BERT权重（小样本建议冻结）
                 device=None):
        """
        BERT文本特征提取器
        :param bert_model_name: 预训练BERT模型名称
        :param output_dim: BERT原始输出维度
        :param align_dim: 特征对齐后的维度（用于多模态融合）
        :param freeze_bert: 是否冻结BERT预训练权重
        :param device: 运行设备（cpu/cuda），自动检测
        """
        super(BertTextEncoder, self).__init__()
        # 自动检测设备
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        # 加载预训练BERT模型
        self.bert_config = BertConfig.from_pretrained(bert_model_name)
        self.bert_model = BertModel.from_pretrained(bert_model_name).to(self.device)
        
        # 冻结BERT权重（训练分类头时避免破坏预训练特征）
        if freeze_bert:
            for param in self.bert_model.parameters():
                param.requires_grad = False
        
        # 特征对齐层（将768维映射到align_dim维）
        self.align_layer = nn.Sequential(
            nn.Linear(output_dim, align_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        ).to(self.device)

    def forward(self, input_ids, attention_mask):
        """
        前向传播提取文本特征
        :param input_ids: 文本编码后的input_ids (batch_size, max_seq_len)
        :param attention_mask: 注意力掩码 (batch_size, max_seq_len)
        :return: 对齐后的文本特征 (batch_size, align_dim)
        """
        # 转换为tensor并移到指定设备
        input_ids = torch.tensor(input_ids, dtype=torch.long).to(self.device)
        attention_mask = torch.tensor(attention_mask, dtype=torch.long).to(self.device)
        
        # BERT前向传播（取[CLS] token的输出作为文本特征）
        bert_output = self.bert_model(input_ids=input_ids, attention_mask=attention_mask)
        cls_feature = bert_output.last_hidden_state[:, 0, :]  # (batch_size, 768)
        
        # 特征对齐
        aligned_feature = self.align_layer(cls_feature)  # (batch_size, align_dim)
        return aligned_feature

    def extract_single_feature(self, text_data):
        """提取单个样本的文本特征（适配缓存数据格式）"""
        if text_data is None:
            return None
        # 构造batch维度（单样本）
        input_ids = np.expand_dims(text_data['input_ids'], 0)
        attention_mask = np.expand_dims(text_data['attention_mask'], 0)
        # 前向传播并返回numpy数组
        with torch.no_grad():
            feature = self.forward(input_ids, attention_mask)
        return feature.cpu().numpy().squeeze()

# 测试代码（运行该文件时执行）
if __name__ == "__main__":
    # 初始化编码器
    text_encoder = BertTextEncoder(freeze_bert=True, align_dim=1024)
    print(f"文本编码器运行设备：{text_encoder.device}")
    
    # 加载之前的文本处理器，生成测试数据
    from data_process.text_processor import TextProcessor
    text_processor = TextProcessor()
    test_text_data = text_processor.load_text_by_guid(212)
    
    # 提取单样本特征
    text_feature = text_encoder.extract_single_feature(test_text_data)
    print(f"单样本文本特征维度：{text_feature.shape}")  # 输出 (1024,)

