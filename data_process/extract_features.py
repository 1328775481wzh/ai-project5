"""
预计算特征提取脚本
================================================================
功能：在训练前一次性提取所有样本的文本和图像特征，保存为缓存文件
目的：加速训练（每个epoch只需训练融合层，不需重复计算特征）

执行流程：
1. 加载所有训练/验证样本
2. 使用冻结的编码器提取特征
3. 保存为 .npz 缓存文件
4. 训练时直接加载缓存特征，跳过编码器计算

"""

import os
import sys
import numpy as np
import torch
from tqdm import tqdm
from sklearn.preprocessing import LabelEncoder

# 添加路径以支持导入
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config.config import CACHE_DIR, DATA_DIR, TRAIN_LABEL_PATH, TEST_LABEL_PATH, TRAIN_CONFIG
from utils.logger import logger
from data_process.batch_processor import BatchDataProcessor
from model.text_encoder import BertTextEncoder
from model.image_encoder import ImageEncoder


class FeatureExtractor:
    """特征提取器：一次性提取所有样本的特征并缓存"""
    
    def __init__(self, device=None, encoder_type='resnet50'):
        """
        初始化特征提取器
        :param device: 运行设备（自动检测DirectML/CUDA/CPU）
        :param encoder_type: 图像编码器类型（resnet50/clip）
        """
        self.device = device if device else TRAIN_CONFIG["device"]
        self.encoder_type = encoder_type
        self.batch_processor = BatchDataProcessor(cache_dir=CACHE_DIR)
        
        logger.info(f"特征提取器初始化 | 设备：{self.device} | 图像编码器：{encoder_type}")
        
        # 初始化编码器（冻结权重）
        self.text_encoder = BertTextEncoder(freeze_bert=True, device=self.device)
        self.image_encoder = ImageEncoder(
            encoder_type=encoder_type,
            freeze_encoder=True,
            device=self.device
        )
        
        # 标签编码
        self.label_encoder = LabelEncoder()
        self.label_encoder.fit(['positive', 'neutral', 'negative'])
    
    def extract_batch_features(self, batch_data):
        """
        提取一个批次的特征
        :param batch_data: 批次数据列表
        :return: (text_feats, image_feats, labels) - 均为numpy数组
        """
        text_feats = []
        image_feats = []
        labels = []
        
        for sample in batch_data:
            try:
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
                    labels.append(self.label_encoder.transform([sample['tag']])[0])
            except Exception as e:
                logger.warning(f"特征提取失败（样本可能损坏）: {e}")
                continue
        
        # 转换为numpy数组
        text_feats = np.array(text_feats) if text_feats else np.array([])
        image_feats = np.array(image_feats) if image_feats else np.array([])
        labels = np.array(labels) if labels else np.array([])
        
        return text_feats, image_feats, labels
    
    def extract_and_cache_features(self, data_split='train', batch_size=32):
        """
        提取指定数据集的所有特征并缓存
        :param data_split: 数据集划分（'train'或'val'）
        :param batch_size: 批次大小（控制内存使用）
        :return: 缓存文件路径
        """
        logger.info(f"\n===== 开始提取{data_split}集特征 =====")
        
        # 加载数据
        data = self.batch_processor.load_cached_data(data_split)
        logger.info(f"加载{data_split}集样本数：{len(data)}")
        
        all_text_feats = []
        all_image_feats = []
        all_labels = []
        all_guids = []
        
        # 按批次提取特征
        num_batches = (len(data) + batch_size - 1) // batch_size
        with tqdm(total=num_batches, desc=f"提取{data_split}集特征") as pbar:
            for i in range(num_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, len(data))
                batch_data = data[start_idx:end_idx]
                
                # 提取批次特征
                text_feats, image_feats, labels = self.extract_batch_features(batch_data)
                
                if len(labels) > 0:
                    all_text_feats.append(text_feats)
                    all_image_feats.append(image_feats)
                    all_labels.append(labels)
                    # 记录GUID便于追溯
                    all_guids.extend([sample['guid'] for sample in batch_data[:len(labels)]])
                
                pbar.update(1)
        
        # 合并所有批次
        all_text_feats = np.vstack(all_text_feats) if all_text_feats else np.array([])
        all_image_feats = np.vstack(all_image_feats) if all_image_feats else np.array([])
        all_labels = np.hstack(all_labels) if all_labels else np.array([])
        
        logger.info(f"{data_split}集特征提取完成")
        logger.info(f"  - 文本特征形状：{all_text_feats.shape}")
        logger.info(f"  - 图像特征形状：{all_image_feats.shape}")
        logger.info(f"  - 标签数量：{len(all_labels)}")
        
        # 保存为缓存文件
        cache_file = os.path.join(CACHE_DIR, f"features_{data_split}_cached.npz")
        np.savez(
            cache_file,
            text_features=all_text_feats,
            image_features=all_image_feats,
            labels=all_labels,
            guids=np.array(all_guids)
        )
        logger.info(f" 缓存已保存至：{cache_file}")
        
        # 计算缓存文件大小
        cache_size_mb = os.path.getsize(cache_file) / (1024 * 1024)
        logger.info(f"   文件大小：{cache_size_mb:.2f} MB")
        
        return cache_file
    
    def extract_all_features(self, batch_size=32):
        """
        提取训练集和验证集的所有特征
        :param batch_size: 批次大小
        :return: (train_cache_file, val_cache_file)
        """
        logger.info(f"\n{'='*60}")
        logger.info(" 开始预计算所有特征（加速模式）")
        logger.info(f"{'='*60}")
        
        # 提取训练集特征
        train_cache = self.extract_and_cache_features('train', batch_size)
        
        # 提取验证集特征
        val_cache = self.extract_and_cache_features('val', batch_size)
        
        return train_cache, val_cache


if __name__ == "__main__":
    # 创建特征提取器并执行
    extractor = FeatureExtractor(encoder_type='resnet50')
    
    # 提取并缓存所有特征
    train_cache, val_cache = extractor.extract_all_features(batch_size=32)
    
    logger.info("\n特征提取完成，现在可以开始训练了！")
    logger.info("运行命令：python run.py")
