from sklearn.metrics import accuracy_score, precision_recall_fscore_support

def calculate_metrics(true_labels, pred_labels, num_classes=3):
    """
    计算多分类任务核心评估指标
    :param true_labels: 真实标签数组（list/np.array）
    :param pred_labels: 预测标签数组（list/np.array）
    :param num_classes: 类别数（此处为3：negative/neutral/positive）
    :return: 包含准确率、宏平均精确率/召回率/F1的字典
    """
    # 准确率
    accuracy = accuracy_score(true_labels, pred_labels)
    # 宏平均精确率、召回率、F1（适配多分类）
    precision, recall, f1, _ = precision_recall_fscore_support(
        true_labels, pred_labels,
        average='macro',  # 宏平均：对所有类别平等加权
        labels=range(num_classes)
    )
    # 保留4位小数，便于对比
    return {
        "accuracy": round(accuracy, 4),
        "precision_macro": round(precision, 4),
        "recall_macro": round(recall, 4),
        "f1_macro": round(f1, 4)
    }