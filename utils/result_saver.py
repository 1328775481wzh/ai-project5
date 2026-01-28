import pandas as pd
import os
import sys

# 添加路径以支持导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import TEST_RESULT_PATH
from .logger import logger

def save_test_predictions(guids, predictions, label_mapping=None):
    """
    保存测试集预测结果
    :param guids: 测试集guid列表
    :param predictions: 模型预测标签（数字/字符串）
    :param label_mapping: 数字到标签的映射（如{0: 'negative', 1: 'neutral', 2: 'positive'}）
    """
    # 如果预测是数字，转换为标签字符串
    if label_mapping is not None:
        predictions = [label_mapping[pred] for pred in predictions]
    
    # 构建DataFrame
    result_df = pd.DataFrame({
        "guid": guids,
        "tag": predictions
    })
    
    # 保存为CSV
    result_df.to_csv(TEST_RESULT_PATH, index=False, encoding="utf-8")
    logger.info(f"测试集预测结果已保存至: {TEST_RESULT_PATH}")

def load_train_labels():
    """加载训练标签（过滤冗余数据，仅保留txt中存在的id）"""
    from config.config import TRAIN_LABEL_PATH
    train_df = pd.read_csv(TRAIN_LABEL_PATH)
    # 过滤空值（理论上训练集无null，做防御性处理）
    train_df = train_df.dropna(subset=["guid", "tag"])
    # 确保guid为整数
    train_df["guid"] = train_df["guid"].astype(int)
    logger.info(f"加载训练标签完成，有效样本数: {len(train_df)}")
    return train_df

def load_test_guids():
    """加载测试集guid（仅保留txt中存在的id）"""
    from config.config import TEST_LABEL_PATH
    test_df = pd.read_csv(TEST_LABEL_PATH)
    # 过滤空值
    test_df = test_df.dropna(subset=["guid"])
    # 确保guid为整数
    test_df["guid"] = test_df["guid"].astype(int)
    test_guids = test_df["guid"].tolist()
    logger.info(f"加载测试集GUID完成，有效样本数: {len(test_guids)}")
    return test_guids
