import torch
import torch.nn as nn
import torchvision.models as models
from transformers import CLIPModel, CLIPProcessor
import numpy as np

class ImageEncoder(nn.Module):
    def __init__(self, 
                 encoder_type='resnet50',  # 'resnet50' 或 'clip'
                 output_dim=None,  # ResNet50:2048, CLIP:512（自动适配）
                 align_dim=1024,  # 特征对齐目标维度
                 freeze_encoder=True,  # 是否冻结编码器权重
                 device=None):
        """
        图像特征提取器（支持ResNet50/CLIP）
        :param encoder_type: 编码器类型
        :param output_dim: 编码器原始输出维度（自动推导）
        :param align_dim: 特征对齐目标维度
        :param freeze_encoder: 是否冻结编码器权重
        :param device: 运行设备
        """
        super(ImageEncoder, self).__init__()
        # 自动检测设备
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.encoder_type = encoder_type.lower()
        
        # 初始化编码器
        if self.encoder_type == 'resnet50':
            try:
                self.encoder = models.resnet50(weights=models.ResNet50_Weights.DEFAULT).to(self.device)
            except Exception as e:
                print(f"使用新API加载权重失败，正在降级处理: {e}")
                self.encoder = models.resnet50(pretrained=True).to(self.device)
            self.encoder = nn.Sequential(*list(self.encoder.children())[:-1])
            self.output_dim = output_dim if output_dim else 2048
        elif self.encoder_type == 'clip':
            try:
                self.clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(self.device)
                self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
            except Exception as e:
                print(f"警告：CLIP模型下载失败，请检查网络或手动下载: {e}")
                raise
            self.output_dim = output_dim if output_dim else 512
        else:
            raise ValueError("encoder_type 仅支持 'resnet50' 或 'clip'")
        
        # 冻结编码器权重
        if freeze_encoder:
            for param in self.parameters():
                param.requires_grad = False
        
        # 特征对齐层（映射到align_dim维）
        self.align_layer = nn.Sequential(
            nn.Linear(self.output_dim, align_dim),
            nn.ReLU(),
            nn.Dropout(0.1)
        ).to(self.device)

    def forward(self, image_data):
        """
        前向传播提取图像特征
        :param image_data: 图像张量 (batch_size, 3, 224, 224)
        :return: 对齐后的图像特征 (batch_size, align_dim)
        """
        # 转换为tensor并移到指定设备
        image_tensor = torch.tensor(image_data, dtype=torch.float32).to(self.device)
        
        # 编码器前向传播
        if self.encoder_type == 'resnet50':
            encoder_output = self.encoder(image_tensor)  # (batch_size, 2048, 1, 1)
            encoder_feature = encoder_output.view(encoder_output.size(0), -1)  # (batch_size, 2048)
        elif self.encoder_type == 'clip':
            encoder_feature = self.clip_model.get_image_features(pixel_values=image_tensor)  # (batch_size, 512)
        
        # 特征对齐
        aligned_feature = self.align_layer(encoder_feature)  # (batch_size, align_dim)
        return aligned_feature

    def extract_single_feature(self, image_data):
        """提取单个样本的图像特征（适配缓存数据格式）"""
        if image_data is None:
            return None
        # 构造batch维度（单样本）
        image_batch = np.expand_dims(image_data, 0)
        # 前向传播并返回numpy数组
        with torch.no_grad():
            feature = self.forward(image_batch)
        return feature.cpu().numpy().squeeze()

# 测试代码（运行该文件时执行）
if __name__ == "__main__":
    # 测试ResNet50编码器
    print("=== 测试ResNet50编码器 ===")
    resnet_encoder = ImageEncoder(encoder_type='resnet50', align_dim=1024, freeze_encoder=True)
    print(f"ResNet50运行设备：{resnet_encoder.device}")
    
    # 加载之前的图像处理器，生成测试数据
    from data_process.image_processor import ImageProcessor
    image_processor = ImageProcessor()
    test_image_data = image_processor.load_image_by_guid(212, is_train=False)
    
    # 提取单样本特征
    resnet_feature = resnet_encoder.extract_single_feature(test_image_data)
    print(f"ResNet50单样本图像特征维度：{resnet_feature.shape}")  # 输出 (1024,)
    
    # 测试CLIP编码器
    print("\n=== 测试CLIP编码器 ===")
    clip_encoder = ImageEncoder(encoder_type='clip', align_dim=1024, freeze_encoder=True)
    clip_feature = clip_encoder.extract_single_feature(test_image_data)
    print(f"CLIP单样本图像特征维度：{clip_feature.shape}")  # 输出 (1024,)
