import os
import sys
import numpy as np
from PIL import Image
import torch
from torchvision import transforms

# 添加上级目录到路径，以支持导入config
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config.config import DATA_DIR

class ImageProcessor:
    def __init__(self, image_size=224, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
        """
        初始化图像处理器
        :param image_size: 图像目标尺寸（224×224）
        :param mean: 归一化均值（ImageNet标准）
        :param std: 归一化标准差（ImageNet标准）
        """
        self.image_size = image_size
        # 训练集图像增强：Resize + 随机翻转 + 随机裁剪 + 归一化
        self.train_transform = transforms.Compose([
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomCrop(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])
        # 验证/测试集图像处理：Resize + 归一化（无增强）
        self.val_test_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std)
        ])

    def process_image(self, image_path, is_train=True):
        """处理单张图像"""
        try:
            with Image.open(image_path).convert('RGB') as img:
                if is_train:
                    img_tensor = self.train_transform(img)
                else:
                    img_tensor = self.val_test_transform(img)
            # 转换为numpy数组（方便后续处理）
            return img_tensor.numpy()
        except FileNotFoundError:
            print(f"警告：图像文件 {image_path} 不存在，返回空值")
            return None

    def load_image_by_guid(self, guid, data_dir=None, is_train=True):
        """根据guid加载并处理对应的图像文件"""
        if data_dir is None:
            data_dir = DATA_DIR
        image_path = os.path.join(data_dir, f"{guid}.jpg")
        return self.process_image(image_path, is_train)

# 测试代码（运行该文件时执行）
if __name__ == "__main__":
    processor = ImageProcessor()
    # 测试guid=212的图像处理
    image_data = processor.load_image_by_guid(212, is_train=False)
    print("图像处理结果示例：")
    print(f"图像张量形状：{image_data.shape}")  # 输出 (3, 224, 224)
