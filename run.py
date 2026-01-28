import os
import sys
import torch
# 确保项目根目录加入Python路径（解决模块导入问题）
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# 导入核心模块
from train.trainer import ModelTrainer
from predict.test_inference import TestInferencer
from utils.logger import logger
from config.config import RESULT_DIR, DEVICE  # 直接从config导入已检测好的DEVICE

# ===================== 实验配置（可根据需求调整） =====================
FUSION_STRATEGIES = ['early', 'late', 'clip']  # 三种融合策略
ENCODER_TYPE = 'resnet50'                      # 图像编码器类型
# ✅ 关键修复：不再重复检测设备，直接使用config中已正确检测的DEVICE
# 核心指标选择（可选：f1/accuracy/precision/recall）
BEST_METRIC_KEY = "f1"  # 统一使用该变量名，修复MAX_METRIC_KEY未定义问题

# ===================== 全局变量（存储实验结果） =====================
experiment_results = {}  # 存储所有策略的指标和模型路径
best_strategy = None     # 最优融合策略
best_metrics = {BEST_METRIC_KEY: 0.0}  # 最优模型指标
best_model_path = ""     # 最优模型路径

if __name__ == "__main__":
    logger.info(f"\n=====================================")
    logger.info(f"开始多模态融合策略对比实验")
    logger.info(f"=====================================")
    logger.info(f"实验配置 | 融合策略：{FUSION_STRATEGIES} | 编码器：{ENCODER_TYPE} | 设备：{DEVICE}")
    logger.info(f"最优指标：{BEST_METRIC_KEY} | 模型保存目录：{RESULT_DIR}")
    logger.info(f"=====================================\n")

    # 1. 遍历所有融合策略执行训练+测试
    for idx, fusion_type in enumerate(FUSION_STRATEGIES, 1):
        logger.info(f"\n========== 第{idx}/{len(FUSION_STRATEGIES)}轮：{fusion_type}融合策略 ==========")
        
        # -------------------------- 步骤1：训练模型 --------------------------
        logger.info(f"\n【1/2】开始训练{fusion_type}模型...")
        try:
            trainer = ModelTrainer(
                fusion_type=fusion_type,
                encoder_type=ENCODER_TYPE,
                device=DEVICE  # 传递config中已检测的设备
            )
            # 训练模型（返回验证集最优指标 + 模型保存路径）
            val_metrics, model_path = trainer.train()
            # 修复：将MAX_METRIC_KEY改为BEST_METRIC_KEY
            logger.info(f"✅ {fusion_type}模型训练完成 | 验证集最优{BEST_METRIC_KEY}：{val_metrics[BEST_METRIC_KEY]:.4f}")
            logger.info(f"📌 模型保存路径：{model_path}")
        except Exception as e:
            logger.error(f"❌ {fusion_type}模型训练失败：{str(e)}")
            continue  # 跳过失败的策略，继续下一个
        
        # -------------------------- 步骤2：测试集推理 --------------------------
        logger.info(f"\n【2/2】开始{fusion_type}模型测试集推理...")
        try:
            inferencer = TestInferencer(
                fusion_type=fusion_type,
                encoder_type=ENCODER_TYPE,
                model_path=model_path,  # 加载当前策略的模型
                device=DEVICE,          # 传递config中已检测的设备
                is_evaluate=False       # 无标签模式：生成提交文件
            )
            # 执行测试集推理，生成预测结果
            test_results = inferencer.batch_predict()
            logger.info(f"✅ {fusion_type}模型测试完成 | 生成提交文件")
        except Exception as e:
            logger.error(f"❌ {fusion_type}模型测试失败：{str(e)}")
            continue
        
        # -------------------------- 步骤3：记录实验结果 --------------------------
        experiment_results[fusion_type] = {
            "val_metrics": val_metrics,    # 验证集指标
            "model_path": model_path       # 模型路径
        }
        
        # -------------------------- 步骤4：更新最优模型（基于验证集指标） --------------------------
        if val_metrics[BEST_METRIC_KEY] > best_metrics[BEST_METRIC_KEY]:
            best_metrics = val_metrics
            best_strategy = fusion_type
            best_model_path = model_path
            logger.info(f"📈 更新最优模型：{fusion_type}（{BEST_METRIC_KEY}：{val_metrics[BEST_METRIC_KEY]:.4f}）")

    # 2. 输出实验汇总结果
    logger.info(f"\n=====================================")
    logger.info(f"所有融合策略实验完成 | 结果汇总")
    logger.info(f"=====================================")
    
    if not experiment_results:
        logger.error("❌ 所有融合策略实验均失败！")
    else:
        # 打印每个策略的详细指标
        for fusion_type, results in experiment_results.items():
            logger.info(f"\n【{fusion_type}】策略详情：")
            logger.info(f"  🧪 验证集 | 准确率：{results['val_metrics']['accuracy']:.4f} | F1值：{results['val_metrics']['f1']:.4f}")
            logger.info(f"  � 模型路径：{results['model_path']}")
        
        # 打印最优模型信息
        logger.info(f"\n=====================================")
        logger.info(f"最优模型选择结果（基于{BEST_METRIC_KEY}）")
        logger.info(f"=====================================")
        logger.info(f"🏆 最优融合策略：{best_strategy}")
        logger.info(f"📊 最优验证集指标 | 准确率：{best_metrics['accuracy']:.4f} | F1值：{best_metrics['f1']:.4f}")
        logger.info(f"📁 最优模型路径：{best_model_path}")
        logger.info(f"\n💡 请使用【{best_strategy}】策略的模型进行最终实验！")
        
        # ========== 新增：合并所有策略的提交文件，选择最优结果 ==========
        import pandas as pd
        
        logger.info(f"\n========== 合并所有策略的提交文件 ==========")
        # 加载所有策略的提交文件
        all_submissions = {}
        for fusion_type in FUSION_STRATEGIES:
            submit_path = os.path.join(RESULT_DIR, f"submit_{fusion_type}.csv")
            if os.path.exists(submit_path):
                try:
                    df = pd.read_csv(submit_path)
                    all_submissions[fusion_type] = df
                    logger.info(f"✅ 加载 {fusion_type} 提交文件：{submit_path}")
                except Exception as e:
                    logger.warning(f"⚠️  无法加载 {fusion_type} 提交文件：{str(e)}")
        
        # 生成最终提交文件（使用最优策略）
        if best_strategy and best_strategy in all_submissions:
            final_submit = all_submissions[best_strategy]
            final_submit_path = os.path.join(RESULT_DIR, "submit.csv")
            final_submit.to_csv(final_submit_path, index=False, encoding='utf-8')
            logger.info(f"✅ 最终提交文件已保存：{final_submit_path}")
            logger.info(f"   来源：{best_strategy} 融合策略（F1值：{best_metrics['f1']:.4f}）")

    logger.info(f"\n=====================================")
    logger.info(f"实验流程全部结束")
    logger.info(f"=====================================")
