import os
import sys
import pickle
import logging  
import pandas as pd
from tqdm import tqdm  

# 配置日志（与报错日志格式对齐）
logging.basicConfig(
    level=logging.ERROR,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('multi_modal_sentiment')

# 添加上级目录到路径，以支持导入config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .text_processor import TextProcessor
from .image_processor import ImageProcessor
from .data_splitter import DataSplitter
from config.config import DATA_DIR, TRAIN_LABEL_PATH, CACHE_DIR

class BatchDataProcessor:
    def __init__(self, 
                 data_dir=None,
                 split_dir=None,
                 cache_dir=None,
                 max_seq_len=128,
                 image_size=224,
                 random_state=42):
        """
        批量数据处理器初始化（核心：仅处理txt中指定的guid）
        :param data_dir: 原始数据（txt/jpg）存放路径（默认从config读取）
        :param split_dir: 划分后的train_split.txt/val_split.txt路径（默认为ROOT_DIR）
        :param cache_dir: 缓存文件保存路径（默认从config读取）
        :param max_seq_len: 文本最大长度
        :param image_size: 图像尺寸
        :param random_state: 随机种子
        """
        self.data_dir = data_dir if data_dir else DATA_DIR
        self.split_dir = split_dir if split_dir else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.cache_dir = cache_dir if cache_dir else CACHE_DIR
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # 初始化文本/图像处理器
        self.text_processor = TextProcessor(max_seq_len=max_seq_len)
        self.image_processor = ImageProcessor(image_size=image_size)
        
        # 初始化数据划分器（已过滤有效guid）
        self.data_splitter = DataSplitter(
            data_dir=data_dir,  # 传入数据目录用于校验
            random_state=random_state
        )
        self.train_df, self.val_df = self.data_splitter.split_train_val(save_dir=split_dir)

    def _process_single_sample(self, guid, is_train=True):
        """处理单个样本（文本+图像）"""
        # 处理文本
        text_data = self.text_processor.load_text_by_guid(guid, self.data_dir)
        # 处理图像
        image_data = self.image_processor.load_image_by_guid(guid, self.data_dir, is_train=is_train)
        return {
            'guid': guid,
            'text_input_ids': text_data['input_ids'] if text_data else None,
            'text_attention_mask': text_data['attention_mask'] if text_data else None,
            'image_data': image_data,
            'is_valid': text_data is not None and image_data is not None  # 标记是否有效样本
        }

    def batch_process(self, dataset_type='train'):
        """
        批量处理数据集（仅处理txt中指定的guid）
        :param dataset_type: 'train' 或 'val'，指定处理训练集/验证集
        :return: 处理后的数据集列表，同时保存为缓存文件
        """
        # 增强参数校验，记录错误日志+明确报错信息
        valid_types = ('train', 'val')
        if dataset_type not in valid_types:
            logger.error(f" 调用batch_process时传入非法dataset_type：{dataset_type}，合法值为{valid_types}")
            raise ValueError(f"dataset_type 只能是 'train' 或 'val'，当前传入值：{dataset_type}")
        
        # 选择要处理的数据集（已过滤为txt中的有效guid）
        if dataset_type == 'train':
            df = self.train_df
            cache_path = os.path.join(self.cache_dir, 'train_processed.pkl')
        elif dataset_type == 'val':
            df = self.val_df
            cache_path = os.path.join(self.cache_dir, 'val_processed.pkl')
        
        # 批量处理样本（仅处理df中的guid，完全匹配train.txt）
        processed_data = []
        guids = df['guid'].tolist()
        tags = df['tag'].tolist()
        
        print(f"\n开始批量处理{dataset_type}集（仅处理train.txt中指定的guid，共{len(guids)}个）...")
        for guid, tag in tqdm(zip(guids, tags), total=len(guids)):
            sample = self._process_single_sample(guid, is_train=(dataset_type=='train'))
            sample['tag'] = tag  # 加入标签
            processed_data.append(sample)
        
        # 过滤无效样本（文本/图像缺失）
        valid_data = [s for s in processed_data if s['is_valid']]
        print(f"{dataset_type}集处理完成：有效样本{len(valid_data)}/{len(processed_data)}")
        
        # 保存为缓存文件（pickle格式，加载速度快）
        with open(cache_path, 'wb') as f:
            pickle.dump(valid_data, f)
        print(f"{dataset_type}集缓存文件已保存至：{cache_path}")
        
        return valid_data

    def load_cached_data(self, dataset_type='train'):
        """加载缓存的预处理数据（仅包含txt中指定的guid）"""
        # 为load_cached_data补充参数校验（提前拦截错误）
        valid_types = ('train', 'val')
        if dataset_type not in valid_types:
            logger.error(f" 调用load_cached_data时传入非法dataset_type：{dataset_type}，合法值为{valid_types}")
            raise ValueError(f"dataset_type 只能是 'train' 或 'val'，当前传入值：{dataset_type}")
        
        cache_path = os.path.join(self.cache_dir, f'{dataset_type}_processed.pkl')
        
        # 如果缓存不存在，自动生成
        if not os.path.exists(cache_path):
            print(f"警告：{dataset_type}集缓存文件不存在，正在自动生成缓存...")
            self.batch_process(dataset_type=dataset_type)
        
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        print(f"成功加载{dataset_type}集缓存数据：共{len(data)}个有效样本（均来自train.txt）")
        return data

# 测试代码（运行该文件时执行）
if __name__ == "__main__":
    # 初始化批量处理器
    batch_processor = BatchDataProcessor()
    
    # 批量处理训练集（仅处理train.txt中的guid）
    train_data = batch_processor.batch_process(dataset_type='train')
    
    # 批量处理验证集
    val_data = batch_processor.batch_process(dataset_type='val')
    
    # 测试加载缓存数据
    cached_train_data = batch_processor.load_cached_data(dataset_type='train')
    # 打印第一个样本的信息
    print("\n缓存数据示例（第一个训练样本）：")
    print(f"guid: {cached_train_data[0]['guid']}")
    print(f"tag: {cached_train_data[0]['tag']}")
    print(f"文本input_ids长度: {len(cached_train_data[0]['text_input_ids'])}")
    print(f"图像数据形状: {cached_train_data[0]['image_data'].shape}")