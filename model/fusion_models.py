import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class MultimodalFusion(nn.Module):
    """多模态融合基类（定义统一接口）"""
    def __init__(self, input_dim=1024, num_classes=3, device=None):
        super(MultimodalFusion, self).__init__()
        self.input_dim = input_dim  # 单模态特征维度（1024）
        self.num_classes = num_classes  # 情感分类数（positive/neutral/negative）
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')

    def forward(self, text_feature, image_feature):
        """
        前向传播融合特征
        :param text_feature: 文本特征 (batch_size, input_dim)
        :param image_feature: 图像特征 (batch_size, input_dim)
        :return: 融合特征/分类概率 (batch_size, ...)
        """
        raise NotImplementedError("子类必须实现forward方法")

# -------------------------- 策略1：早期融合（Early Fusion） --------------------------
class EarlyFusion(MultimodalFusion):
    """早期融合：特征拼接 + 自注意力加权 + 分类"""
    def __init__(self, input_dim=1024, num_classes=3, attention_hidden_dim=512, device=None):
        super(EarlyFusion, self).__init__(input_dim, num_classes, device)
        
        # 特征拼接后维度（1024*2=2048）
        concat_dim = input_dim * 2
        
        # 自注意力层（加权融合文本+图像特征）
        self.attention = nn.Sequential(
            nn.Linear(concat_dim, attention_hidden_dim),
            nn.Tanh(),
            nn.Linear(attention_hidden_dim, 1),
            nn.Softmax(dim=1)
        ).to(self.device)
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(concat_dim, input_dim),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(input_dim, num_classes)
        ).to(self.device)

    def forward(self, text_feature, image_feature):
        # 转换为tensor并移到设备
        text_feat = text_feature.float().to(self.device)
        image_feat = image_feature.float().to(self.device)


        # 特征拼接 (batch_size, 2048)
        concat_feat = torch.cat([text_feat, image_feat], dim=1)
        
        # 注意力加权
        attention_weights = self.attention(concat_feat)  # (batch_size, 1)
        weighted_feat = concat_feat * attention_weights  # (batch_size, 2048)
        
        # 分类预测
        logits = self.classifier(weighted_feat)  # (batch_size, 3)
        probs = F.softmax(logits, dim=1)  # (batch_size, 3)
        return probs

# -------------------------- 策略2：晚期融合（Late Fusion） --------------------------
class LateFusion(MultimodalFusion):
    """晚期融合：单模态分类后加权投票/平均"""
    def __init__(self, input_dim=1024, num_classes=3, text_weight=0.5, image_weight=0.5, device=None):
        super(LateFusion, self).__init__(input_dim, num_classes, device)
        
        # 文本单模态分类头
        self.text_classifier = nn.Sequential(
            nn.Linear(input_dim, input_dim//2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(input_dim//2, num_classes)
        ).to(self.device)
        
        # 图像单模态分类头
        self.image_classifier = nn.Sequential(
            nn.Linear(input_dim, input_dim//2),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(input_dim//2, num_classes)
        ).to(self.device)
        
        # 融合权重（可训练/固定，这里先固定）
        self.text_weight = text_weight
        self.image_weight = image_weight

    def forward(self, text_feature, image_feature):
        # 转换为tensor并移到设备
        text_feat = text_feature.clone().detach().float().to(self.device)
        image_feat = image_feature.clone().detach().float().to(self.device)
        
        # 单模态分类预测
        text_logits = self.text_classifier(text_feat)  # (batch_size, 3)
        image_logits = self.image_classifier(image_feat)  # (batch_size, 3)
        
        # 加权融合概率
        text_probs = F.softmax(text_logits, dim=1)
        image_probs = F.softmax(image_logits, dim=1)
        fused_probs = (text_probs * self.text_weight) + (image_probs * self.image_weight)
        return fused_probs

# -------------------------- 策略3：CLIP跨模态融合 --------------------------
class CLIPFusion(MultimodalFusion):
    """CLIP融合：文本-图像相似度加权 + 特征融合 + 分类"""
    def __init__(self, input_dim=1024, num_classes=3, device=None):
        super(CLIPFusion, self).__init__(input_dim, num_classes, device)
        
        # 特征融合层（移除DirectML不兼容的LayerNorm，用BatchNorm代替）
        self.fusion_layer = nn.Sequential(
            nn.Linear(input_dim*2, input_dim),
            nn.BatchNorm1d(input_dim),
            nn.ReLU(),
            nn.Dropout(0.2)
        ).to(self.device)
        
        # 分类头
        self.classifier = nn.Linear(input_dim, num_classes).to(self.device)

    def forward(self, text_feature, image_feature):
        # 转换为tensor并移到设备
        text_feat = text_feature.clone().detach().float().to(self.device)
        image_feat = image_feature.clone().detach().float().to(self.device)
        
        # 手动L2归一化（简洁且DirectML兼容）
        text_norm = text_feat / (torch.norm(text_feat, p=2, dim=1, keepdim=True) + 1e-8)
        image_norm = image_feat / (torch.norm(image_feat, p=2, dim=1, keepdim=True) + 1e-8)
        
        # 计算文本-图像相似度（点积）
        similarity = torch.sum(text_norm * image_norm, dim=1, keepdim=True)  # (batch_size, 1)
        similarity_weight = torch.sigmoid(similarity)  # 映射到0-1
        
        # 加权融合特征
        weighted_text = text_feat * similarity_weight
        weighted_image = image_feat * (1.0 - similarity_weight)
        fused_feat = torch.cat([weighted_text, weighted_image], dim=1)  # (batch_size, 2048)
        
        # 特征融合 + 分类
        fused_feat = self.fusion_layer(fused_feat)  # (batch_size, 1024)
        logits = self.classifier(fused_feat)  # (batch_size, 3)
        probs = F.softmax(logits, dim=1)  # (batch_size, 3)
        return probs

# -------------------------- 融合策略工厂（一键切换） --------------------------
def get_fusion_model(fusion_type='early', input_dim=1024, num_classes=3, device=None):
    """
    融合模型工厂函数
    :param fusion_type: 'early'/'late'/'clip'
    :param input_dim: 单模态特征维度
    :param num_classes: 分类数
    :param device: 运行设备
    :return: 融合模型实例
    """
    fusion_type = fusion_type.lower()
    if fusion_type == 'early':
        return EarlyFusion(input_dim, num_classes, device=device)
    elif fusion_type == 'late':
        return LateFusion(input_dim, num_classes, device=device)
    elif fusion_type == 'clip':
        return CLIPFusion(input_dim, num_classes, device=device)
    else:
        raise ValueError("fusion_type 仅支持 'early'/'late'/'clip'")

# -------------------------- 测试代码 --------------------------
if __name__ == "__main__":
    # 1. 生成测试特征（模拟单模态编码器输出，1024维）
    batch_size = 8
    input_dim = 1024
    test_text_feat = np.random.randn(batch_size, input_dim)  # 模拟文本特征
    test_image_feat = np.random.randn(batch_size, input_dim)  # 模拟图像特征
    
    # 2. 测试不同融合策略
    print("=== 测试早期融合 ===")
    early_model = get_fusion_model('early', input_dim=input_dim)
    early_probs = early_model(test_text_feat, test_image_feat)
    print(f"早期融合输出形状：{early_probs.shape}")  # (8, 3)
    print(f"早期融合概率和：{torch.sum(early_probs[0]).item():.4f}")  # 应该≈1.0
    
    print("\n=== 测试晚期融合 ===")
    late_model = get_fusion_model('late', input_dim=input_dim)
    late_probs = late_model(test_text_feat, test_image_feat)
    print(f"晚期融合输出形状：{late_probs.shape}")  # (8, 3)
    
    print("\n=== 测试CLIP融合 ===")
    clip_model = get_fusion_model('clip', input_dim=input_dim)
    clip_probs = clip_model(test_text_feat, test_image_feat)
    print(f"CLIP融合输出形状：{clip_probs.shape}")  # (8, 3)
