import os
from datetime import datetime
import torch

import warnings
warnings.filterwarnings("ignore", message="The operator 'aten::lerp.Scalar_out' is not currently supported on the DML backend")

# ========== DirectML 设备检测（AMD/Intel核显加速） ==========
def _get_device():
    """自动检测最佳计算设备：DirectML > CUDA > CPU"""
    # 1. 优先检查DirectML（AMD/Intel核显）
    try:
        import torch_directml
        if torch_directml.device_count() > 0:
            dml_device = torch_directml.device()
            print(f" 检测到DirectML设备：{dml_device}")
            return dml_device  
    except ImportError:
        print(" 未安装torch_directml，跳过DirectML设备检测")
    except Exception as e:
        print(f" DirectML设备检测失败：{e}")
    
    # 2. 其次检查CUDA（NVIDIA GPU）
    if torch.cuda.is_available():
        cuda_device = torch.device("cuda")
        print(f" 检测到CUDA设备：{cuda_device}")
        return cuda_device
    
    # 3. 默认CPU
    cpu_device = torch.device("cpu")
    print(f" 未检测到GPU加速设备，使用CPU：{cpu_device}")
    return cpu_device

DEVICE = _get_device()

# 项目根路径（兼容不同运行目录）
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ========== 路径配置（统一管理，避免硬编码） ==========
DATASET_DIR = os.path.join(ROOT_DIR, "dataset")
DATA_DIR = os.path.join(DATASET_DIR, "data")  # 图像/文本原始数据目录
TRAIN_LABEL_PATH = os.path.join(DATASET_DIR, "train.txt")  # 训练集标签文件
TEST_LABEL_PATH = os.path.join(DATASET_DIR, "test_without_label.txt")  # 无标签测试集
TEST_WITH_LABEL_PATH = os.path.join(DATASET_DIR, "test.txt")  # 有标签测试集（评估用）

# 缓存/结果/日志路径（自动创建）
CACHE_DIR = os.path.join(ROOT_DIR, "cache")  # 特征缓存目录
RESULT_DIR = os.path.join(ROOT_DIR, "results")  # 模型/预测结果保存目录
LOG_DIR = os.path.join(ROOT_DIR, "logs")  # 日志目录
for dir_path in [CACHE_DIR, RESULT_DIR, LOG_DIR]:
    os.makedirs(dir_path, exist_ok=True)
    print(f" 确保目录存在：{dir_path}")

# ========== 训练配置 ==========
TRAIN_CONFIG = {
    # 基础训练参数
    "batch_size": 32,               # 批次大小（适配DirectML/CUDA内存）
    "epochs": 20,                   # 最大训练轮数（精度模式：20个epoch）
    "lr": 2e-4,                     # 融合层学习率（主学习率）
    "seed": 42,                     # 随机种子（保证可复现）
    "val_split": 0.2,               # 训练集拆分验证集比例
    "device": DEVICE,               # 自动检测的计算设备
    "patience": 10,                 # 早停耐心值（10轮无提升则停止）
    "step_size": 15,                # 学习率衰减步长（衰减更慢）
    "gamma": 0.8,                   # 学习率衰减系数
    # 路径参数
    "cache_dir": CACHE_DIR,
    "TRAIN_LABEL_PATH": TRAIN_LABEL_PATH,
    "TEST_LABEL_PATH": TEST_LABEL_PATH,
    "TEST_WITH_LABEL_PATH": TEST_WITH_LABEL_PATH,  # 有标签测试集路径
    "DATA_DIR": DATA_DIR,
    # 精度优化参数（精度模式：解冻预训练权重+差分学习率）
    "freeze_bert": False,           #  False：微调 BERT
    "freeze_encoder": False,        #  False：微调图像编码器
    "use_class_weights": True,      #  使用类别权重（解决样本不平衡）
    "encoder_lr": 1e-5,             #  编码器学习率（极小，保护预训练知识）
    "weight_decay": 1e-5,           #  权重衰减（防止过拟合）
    "gradient_clip_norm": 1.0,      #  梯度裁剪（防止梯度爆炸）
}

# ========== 测试配置（适配test_inference.py） ==========
TEST_CONFIG = {
    "batch_size": 32,               # 测试批次大小（与训练一致）
    "device": DEVICE,               # 测试设备（与训练一致）
    "cache_dir": CACHE_DIR,         # 特征缓存目录
    "result_dir": RESULT_DIR,       # 预测结果保存目录
}

# ========== 模型配置（多模态融合模型参数） ==========
MODEL_CONFIG = {
    "text_embedding_dim": 768,      # BERT输出维度（固定）
    "image_embedding_dim": 2048,    # ResNet50输出维度（固定）
    "hidden_dim": 512,              # 融合层隐藏维度
    "num_classes": 3,               # 分类数（negative/neutral/positive）
    "dropout": 0.1,                 # Dropout率（防止过拟合）
    "fusion_dropout": 0.2,          # 新增：融合层Dropout率
}

# ========== 日志/结果文件配置 ==========
# 日志文件名称（按时间戳命名，避免覆盖）
LOG_FILE = os.path.join(LOG_DIR, f"train_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
# 测试集预测结果保存路径（提交用）
TEST_RESULT_PATH = os.path.join(RESULT_DIR, "submit.csv")  
# 最优模型保存路径模板（按融合策略命名）
BEST_MODEL_PATH_TEMPLATE = os.path.join(RESULT_DIR, "{fusion_type}_best_model.pth")