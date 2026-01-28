import os
import sys
import pickle
import pandas as pd
from tqdm import tqdm

# 添加上级目录到路径，以支持导入config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from .text_processor import TextProcessor
from .image_processor import ImageProcessor
from config.config import DATA_DIR, TEST_LABEL_PATH, CACHE_DIR

class TestDataProcessor:
    def __init__(self, 
                 test_label_path=None,
                 data_dir=None,
                 cache_dir=None,
                 max_seq_len=128,
                 image_size=224):
        """
        测试集数据处理器（仅处理test_without_label.txt中的guid）
        :param test_label_path: 测试标签文件路径（默认从config读取）
        :param data_dir: 原始数据路径（默认从config读取）
        :param cache_dir: 缓存目录（默认从config读取）
        :param max_seq_len: 文本最大长度
        :param image_size: 图像尺寸
        """
        self.test_label_path = test_label_path if test_label_path else TEST_LABEL_PATH
        self.data_dir = data_dir if data_dir else DATA_DIR
        self.cache_dir = cache_dir if cache_dir else CACHE_DIR
        os.makedirs(self.cache_dir, exist_ok=True)
        
        # 初始化处理器
        self.text_processor = TextProcessor(max_seq_len=max_seq_len)
        self.image_processor = ImageProcessor(image_size=image_size)
        
        # 加载并过滤测试集guid
        self.test_df = self._load_and_filter_test_guids()

    def _check_guid_valid(self, guid):
        """校验测试集guid是否存在对应文件"""
        txt_path = os.path.join(self.data_dir, f"{guid}.txt")
        jpg_path = os.path.join(self.data_dir, f"{guid}.jpg")
        return os.path.exists(txt_path) and os.path.exists(jpg_path)

    def _load_and_filter_test_guids(self):
        """加载test_without_label.txt并过滤无效guid"""
        if not os.path.exists(self.test_label_path):
            raise FileNotFoundError(f"测试标签文件 {self.test_label_path} 不存在")
        
        test_df = pd.read_csv(self.test_label_path)
        # 过滤无效guid（仅保留有对应文件的）
        test_df['is_valid_guid'] = test_df['guid'].apply(self._check_guid_valid)
        valid_test_df = test_df[test_df['is_valid_guid']].reset_index(drop=True)
        
        print(f"原始test_without_label.txt样本数：{len(test_df)}")
        print(f"过滤后有效样本数：{len(valid_test_df)}")
        return valid_test_df[['guid', 'tag']]  # 仅保留必要列

    def load_cached_data(self, dataset_type='test'):
        """加载缓存的预处理数据，不存在时自动生成"""
        cache_path = os.path.join(self.cache_dir, f'{dataset_type}_processed.pkl')
        
        # 如果缓存不存在，自动生成
        if not os.path.exists(cache_path):
            print(f"警告：{dataset_type}集缓存文件不存在，正在自动生成缓存...")
            return self.batch_process_test_data()
        
        with open(cache_path, 'rb') as f:
            data = pickle.load(f)
        return data

    def batch_process_test_data(self):
        """批量处理测试集数据（仅处理txt中的guid）"""
        cache_path = os.path.join(self.cache_dir, 'test_processed.pkl')
        guids = self.test_df['guid'].tolist()
        tags = self.test_df['tag'].tolist()  # 获取对应的标签
        
        print(f"\n开始批量处理测试集（仅处理test_without_label.txt中指定的guid，共{len(guids)}个）...")
        processed_data = []
        for guid, tag in tqdm(zip(guids, tags), total=len(guids)):
            # 处理文本（测试集无增强）
            text_data = self.text_processor.load_text_by_guid(guid, self.data_dir)
            # 处理图像（测试集无增强）
            image_data = self.image_processor.load_image_by_guid(guid, self.data_dir, is_train=False)
            
            processed_data.append({
                'guid': guid,
                'tag': tag,  # 添加标签字段（如果没有标签则为nan或默认值）
                'text_input_ids': text_data['input_ids'] if text_data else None,
                'text_attention_mask': text_data['attention_mask'] if text_data else None,
                'image_data': image_data,
                'is_valid': text_data is not None and image_data is not None
            })
        
        # 过滤无效样本
        valid_data = [s for s in processed_data if s['is_valid']]
        print(f"测试集处理完成：有效样本{len(valid_data)}/{len(processed_data)}")
        
        # 保存缓存
        with open(cache_path, 'wb') as f:
            pickle.dump(valid_data, f)
        print(f"测试集缓存文件已保存至：{cache_path}")
        return valid_data

# 测试代码
if __name__ == "__main__":
    test_processor = TestDataProcessor()
    test_processor.batch_process_test_data()
