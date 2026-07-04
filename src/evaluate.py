"""
评估模块 - 用电量预测
"""
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import config

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'STSong']
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


def evaluate(model, test_loader, region_scalers, device=None):
    """
    评估模型

    Args:
        model: 训练好的模型
        test_loader: 测试数据加载器
        region_scalers: {region_id: StandardScaler} 区域归一化器，用于反归一化
        device: 设备

    Returns:
        results: {region_id: {"mae":, "rmse":, "predictions":, "actuals":}}
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.eval()
    model = model.to(device)

    # 按区域收集结果
    region_results = {i: {"predictions": [], "actuals": []} for i in range(config.NUM_REGIONS)}

    with torch.no_grad():
        for batch in test_loader:
            inputs, targets, region_ids = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            region_ids = region_ids.squeeze().to(device)

            # 预测
            outputs = model(inputs, region_ids)

            # 反归一化
            for i, region_id in enumerate(region_ids.cpu().numpy()):
                # 取对应样本
                pred_normalized = outputs[i].cpu().numpy()
                actual_normalized = targets[i].cpu().numpy()

                # 反归一化
                scaler = region_scalers[region_id]
                pred = scaler.inverse_transform(pred_normalized.reshape(-1, 1)).flatten()
                actual = scaler.inverse_transform(actual_normalized.reshape(-1, 1)).flatten()

                region_results[region_id]["predictions"].extend(pred)
                region_results[region_id]["actuals"].extend(actual)

    # 计算各区域指标
    results = {}
    print("\n" + "="*60)
    print("分区域评估结果")
    print("="*60)

    total_mae = 0
    total_rmse = 0

    for region_id, data in region_results.items():
        preds = np.array(data["predictions"])
        actuals = np.array(data["actuals"])

        mae = mean_absolute_error(actuals, preds)
        rmse = np.sqrt(mean_squared_error(actuals, preds))

        results[region_id] = {
            "mae": mae,
            "rmse": rmse,
            "predictions": preds,
            "actuals": actuals
        }

        region_name = config.REGION_NAMES[region_id] if region_id < len(config.REGION_NAMES) else f"Region_{region_id}"
        print(f"区域 {region_id} ({region_name}): MAE = {mae:.2f}, RMSE = {rmse:.2f}")

        total_mae += mae
        total_rmse += rmse

    # 计算平均值
    avg_mae = total_mae / len(region_results)
    avg_rmse = total_rmse / len(region_results)

    print("-"*60)
    print(f"平均: MAE = {avg_mae:.2f}, RMSE = {avg_rmse:.2f}")
    print("="*60)

    return results, avg_mae, avg_rmse


def plot_predictions(results, save_dir=None):
    """
    绘制预测结果对比图

    Args:
        results: evaluate()返回的results字典
        save_dir: 图片保存目录
    """
    if save_dir is None:
        save_dir = config.OUTPUT_DIR

    import os
    os.makedirs(save_dir, exist_ok=True)

    for region_id, data in results.items():
        preds = data["predictions"]
        actuals = data["actuals"]

        # 只绘制前200个点用于可视化
        n_plot = min(200, len(preds))
        x = range(n_plot)

        plt.figure(figsize=(12, 4))
        plt.plot(x, actuals[:n_plot], label='实际值', alpha=0.7)
        plt.plot(x, preds[:n_plot], label='预测值', alpha=0.7)
        plt.title(f"区域 {region_id} ({config.REGION_NAMES[region_id]}) 预测对比")
        plt.xlabel("时间步 (小时)")
        plt.ylabel("用电量 (kWh)")
        plt.legend()
        plt.grid(True, alpha=0.3)

        path = os.path.join(save_dir, f"region_{region_id}_prediction.png")
        plt.savefig(path, dpi=100, bbox_inches='tight')
        plt.close()
        print(f"图片已保存: {path}")


def plot_training_history(train_losses, val_losses, save_dir=None):
    """绘制训练历史"""
    if save_dir is None:
        save_dir = config.OUTPUT_DIR

    import os
    os.makedirs(save_dir, exist_ok=True)

    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label='训练损失')
    plt.plot(val_losses, label='验证损失')
    plt.title("训练历史")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    path = os.path.join(save_dir, "training_history.png")
    plt.savefig(path, dpi=100, bbox_inches='tight')
    plt.close()
    print(f"训练历史图已保存: {path}")
