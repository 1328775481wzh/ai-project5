import re
import os
import sys
import numpy as np
import pandas as pd
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
import nltk
from transformers import BertTokenizer

# 导入配置常量
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import DATA_DIR

# 下载必要的nltk资源（首次运行自动下载）
nltk.download('punkt')
nltk.download('stopwords')

class TextProcessor:
    def __init__(self, max_seq_len=128, bert_model_name='bert-base-uncased'):
        """
        初始化文本处理器
        :param max_seq_len: 文本最大长度（适配BERT输入）
        :param bert_model_name: BERT预训练模型名称
        """
        self.max_seq_len = max_seq_len
        self.tokenizer = BertTokenizer.from_pretrained(bert_model_name)
        self.stop_words = set(stopwords.words('english'))

    def clean_text(self, text):
        """清洗文本：过滤特殊字符、链接、标签等"""
        # 过滤URL链接
        text = re.sub(r'http\S+|www.\S+', '', text)
        # 过滤@用户提及和#话题标签
        text = re.sub(r'@\w+|#\w+', '', text)
        # 过滤非字母数字字符（保留空格和情感符号）
        text = re.sub(r'[^a-zA-Z0-9\s!?.,]', '', text)
        # 去除多余空格
        text = re.sub(r'\s+', ' ', text).strip()
        # 小写转换
        text = text.lower()
        return text

    def tokenize_and_align(self, text):
        """分词并对齐长度（截断/填充）"""
        # 清洗文本
        clean_text = self.clean_text(text)
        # BERT分词（自动添加[CLS]和[SEP]）
        encoding = self.tokenizer(
            clean_text,
            max_length=self.max_seq_len,
            padding='max_length',
            truncation=True,
            return_tensors='np'
        )
        # 返回input_ids和attention_mask（适配BERT输入）
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten()
        }

    def load_text_by_guid(self, guid, data_dir=None):
        """根据guid加载并处理对应的文本文件"""
        if data_dir is None:
            data_dir = DATA_DIR
        text_path = os.path.join(data_dir, f"{guid}.txt")
        try:
            with open(text_path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()
            return self.tokenize_and_align(text)
        except FileNotFoundError:
            print(f"警告：文本文件 {text_path} 不存在，返回空值")
            return None

# 测试代码（运行该文件时执行）
if __name__ == "__main__":
    processor = TextProcessor()
    # 测试guid=212的文本处理（已知为positive样本）
    text_data = processor.load_text_by_guid(212)
    print("文本处理结果示例：")
    print(f"input_ids长度：{len(text_data['input_ids'])}")
    print(f"attention_mask前10个值：{text_data['attention_mask'][:10]}")
