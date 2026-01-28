# Multi-Modal Sentiment Analysis
基于文本+图像双模态数据的情感分类项目，对比Early Fusion（早期融合）、Late Fusion（晚期融合）、CLIP Fusion（跨模态对齐融合）三种策略的性能，采用AMD DirectML实现硬件加速，无需NVIDIA CUDA环境。
仓库地址：https://github.com/1328775481wzh/ai-project5

## 1. 实验环境
### 1.1 硬件配置
| 设备项         | 具体配置                                  |
|----------------|-------------------------------------------|
| 设备名称       | 王志鸿                               |
| 处理器         | AMD Ryzen 7 6800H with Radeon Graphics 3.20 GHz |
| 机带RAM        | 16.0 GB (15.2 GB 可用)                    |
| 设备ID         | 9E09449C-A821-40C2-8E4E-11B3DB5918FA      |
| 产品ID         | 00342-30618-21655-AAOEM                   |
| 系统类型       | 64 位操作系统, 基于 x64 的处理器           |
| 笔和触控       | 为 10 触摸点提供触控支持                  |

### 1.2 软件与加速配置
- 操作系统：Windows 10/11（64位）
- Python版本：≥3.12.4
- 加速方式：AMD DirectML（无需CUDA，利用AMD核显实现硬件加速）
- 镜像源：Hugging Face 镜像（https://hf-mirror.com），解决模型下载超时问题

## 2. 依赖安装
### 2.1 快速安装
1. 克隆项目后，进入项目根目录：
   ```powershell
   cd multi_modal_sentiment
   ```
2. 安装依赖包（建议创建虚拟环境）：
   ```powershell
   pip install -r requirements.txt
   ```
3. 设置Hugging Face镜像源（解决模型下载问题）：
   ```powershell
   $env:HF_ENDPOINT = "https://hf-mirror.com"
   ```
   （可选）永久设置镜像源：右键「此电脑」→「属性」→「高级系统设置」→「环境变量」→ 新增系统变量`HF_ENDPOINT`，值为`https://hf-mirror.com`

### 2.2 requirements.txt
```txt
# 基础核心包
python>=3.12.4
numpy==1.26.4
pandas==3.0.0
scipy==1.16.3
tqdm==4.66.4

# 深度学习框架及配套（CPU版本+DirectML支持）
torch==2.4.1+cpu
torchvision==0.19.1+cpu
transformers==4.37.2
accelerate==1.12.0
torch-directml>=0.2.0  # AMD DirectML加速依赖

# 多模态数据处理包
nltk==3.9.1
opencv-python==4.13.0
pyyaml==6.0.1
scikit-learn==1.8.0

# 可视化包
matplotlib==3.10.8
seaborn==0.13.2

# 日志与文件处理
logging==0.5.1.2
python-dotenv==1.0.1
```

## 3. 项目目录结构
```
multi_modal_sentiment/
├── config/                  # 配置目录
│   ├── config.py            # 全局配置（设备、路径、超参数）
├── run.py                   # 主程序入口（启动实验）
├── requirements.txt         # 依赖清单
├── dataset/                 # 数据集目录
│   ├── train.txt            # 训练集标签（guid,label）
│   ├── test_without_label.txt  # 测试集无标签（guid,null）
│   └── data/                # 原始数据目录
│       └── text/            # 文本+图像文件（txt和jpg同目录，按guid命名）
│           ├── 1.txt
│           ├── 1.jpg
│           ├── 2.txt
│           ├── 2.jpg
│           └── ...
├── data_process/            # 数据处理模块
│   ├── extract_features.py   # 特征提取（文本+BERT/图像+ResNet50）
│   ├── dataset.py           # 数据集加载类
│   ├── data_splitter.py     # 训练集拆分（训练/验证集）
│   ├── text_processor.py    # 文本清洗与预处理
│   └── image_processor.py   # 图像增强与预处理
├── models/                  # 模型模块
│   ├── fusion_model.py      # 多模态融合模型（Early/Late/CLIP）
│   ├── text_encoder.py      # 文本编码器（BERT）
│   └── image_encoder.py     # 图像编码器（ResNet50）
├── predict/                 # 推理模块
│   └── test_inference.py    # 测试集推理与提交文件生成
├── utils/                   # 工具模块
│   ├── logger.py            # 日志配置
│   ├── result_saver.py      # 结果保存
│   ├── device_utils.py      # 设备检测与管理
│   └── metrics.py           # 评估指标计算（准确率/F1等）
├── cache/                   # 特征缓存目录（自动生成）
├── results/                 # 结果目录（自动生成）
│   ├── *.pth                # 最优模型权重
│   ├── submit.csv           # 最优模型提交文件
│   └── submit_*.csv         # 测试集预测结果
└── logs/                    # 日志文件目录（自动生成）
```

## 4. 运行流程
### 4.1 数据准备
- 确保`dataset/train.txt`格式正确（每行`guid,label`，label为positive/negative/neutral）
- 确保`dataset/test_without_label.txt`格式正确（每行`guid,null`）
- 确保`dataset/data/text/`目录下存在与guid对应的`.txt`（文本）和`.jpg`（图像）文件
- 注意：训练数据以`train.txt`中的id及标签为准，自动剔除冗余数据

### 4.2 启动实验
直接运行主程序，自动完成训练、验证、测试全流程：
```powershell
# 启动多模态融合策略对比实验
python run.py
```

### 4.3 运行说明
1. 程序自动检测DirectML设备，优先使用AMD核显加速，无可用加速时自动切换CPU
2. 实验将依次训练Early、Late、CLIP三种融合策略模型，每个模型训练20轮（支持早停）
3. 训练过程中自动保存验证集F1值最优的模型权重至`results/`目录
4. 所有模型训练完成后，自动对测试集进行推理，生成提交文件`submit.csv`（基于最优模型）

## 5. 关键说明
### 5.1 DirectML加速注意事项
- 无需手动配置设备，`config.py`已内置自动检测逻辑：DirectML → CPU
- 若未检测到DirectML，需确保已安装`torch-directml`包，或更新AMD显卡驱动
- 训练时批次大小默认32，若内存不足可在`config.py`中调整`TRAIN_CONFIG["batch_size"]`

### 5.2 模型与超参数调整
- 可在`config.py`中修改超参数（训练轮数、学习率、dropout等）
- 可修改`run.py`中的`fusion_strategies`列表，选择需要对比的融合策略（默认['early', 'late', 'clip']）
- 支持权重冻结/解冻：在`config.py`中调整`TRAIN_CONFIG["freeze_bert"]`和`freeze_encoder`参数

### 5.3 结果查看
- 训练日志：`logs/`目录下的日志文件（含每轮训练损失、验证集指标）
- 最优模型：`results/`目录下的`{fusion_type}_resnet50_best_model.pth`
- 测试集预测结果：`results/submit.csv`（最终提交文件）、`submit_early.csv`/`submit_late.csv`/`submit_clip.csv`（各策略单独结果）

## 6. 致谢
- 文本编码器基于Hugging Face `transformers`库的BERT模型实现
- 图像编码器基于`torchvision`库的ResNet50模型实现
- 跨模态融合逻辑参考CLIP跨模态对齐思想
- 依赖包版本适配AMD DirectML加速环境，确保无CUDA依赖下的性能最优