import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import os
import sys

# 添加上级目录到路径，以支持导入config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import DATA_DIR, TRAIN_LABEL_PATH

class DataSplitter:
    def __init__(self, train_label_path=None, 
                 data_dir=None,
                 random_state=42, test_size=0.2):
        """
        初始化数据划分器（新增data_dir，用于校验guid有效性）
        :param train_label_path: 训练标签文件路径（默认从config读取）
        :param data_dir: 原始数据（txt/jpg）存放路径（默认从config读取）
        :param random_state: 随机种子（确保可复现）
        :param test_size: 验证集比例（8:2划分）
        """
        self.train_label_path = train_label_path if train_label_path else TRAIN_LABEL_PATH
        self.data_dir = data_dir if data_dir else DATA_DIR
        self.random_state = random_state
        self.test_size = test_size
        # 加载训练标签并过滤无效guid
        self.train_labels = self._load_and_filter_labels()

    def _check_guid_valid(self, guid):
        """新增：校验guid是否存在对应的txt和jpg文件"""
        txt_path = os.path.join(self.data_dir, f"{guid}.txt")
        jpg_path = os.path.join(self.data_dir, f"{guid}.jpg")
        return os.path.exists(txt_path) and os.path.exists(jpg_path)

    def _load_and_filter_labels(self):
        """加载train.txt并过滤：仅保留有对应文件的guid"""
        if not os.path.exists(self.train_label_path):
            raise FileNotFoundError(f"训练标签文件 {self.train_label_path} 不存在")
        
        labels = pd.read_csv(self.train_label_path)
        # 过滤无效标签（仅保留positive/neutral/negative）
        valid_tags = ['positive', 'neutral', 'negative']
        labels = labels[labels['tag'].isin(valid_tags)].reset_index(drop=True)
        
        # 核心修改：过滤train.txt中无对应文件的guid（排除冗余/无效guid）
        labels['is_valid_guid'] = labels['guid'].apply(self._check_guid_valid)
        valid_labels = labels[labels['is_valid_guid']].reset_index(drop=True)
        
        # 打印过滤日志
        print(f"原始train.txt样本数：{len(labels)}")
        print(f"过滤后有效样本数（有对应txt/jpg）：{len(valid_labels)}")
        print(f"过滤掉的无效guid数：{len(labels) - len(valid_labels)}")
        
        return valid_labels

    def split_train_val(self, save_dir=None):
        """划分训练集和验证集，保存为csv文件"""
        # 如果不指定保存目录，使用config中的ROOT_DIR
        if save_dir is None:
            save_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        # 按标签分层划分（仅用过滤后的有效样本）
        train_df, val_df = train_test_split(
            self.train_labels,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=self.train_labels['tag']
        )
        # 保存文件（仅包含有效guid）
        train_save_path = f"{save_dir}train_split.txt"
        val_save_path = f"{save_dir}val_split.txt"
        # 移除临时校验列，只保留guid和tag
        train_df = train_df[['guid', 'tag']].reset_index(drop=True)
        val_df = val_df[['guid', 'tag']].reset_index(drop=True)
        
        train_df.to_csv(train_save_path, index=False)
        val_df.to_csv(val_save_path, index=False)
        
        print(f"\n数据划分完成！")
        print(f"训练集样本数：{len(train_df)}")
        print(f"验证集样本数：{len(val_df)}")
        print(f"训练集标签分布：\n{train_df['tag'].value_counts()}")
        print(f"验证集标签分布：\n{val_df['tag'].value_counts()}")
        
        return train_df, val_df

# 测试代码（运行该文件时执行）
if __name__ == "__main__":
    splitter = DataSplitter()
    splitter.split_train_val()