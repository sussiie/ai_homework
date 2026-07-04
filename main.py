"""
主入口 - 用电量预测
"""
import torch
import os
import config
from src.dataset import load_and_preprocess_data, create_dataloaders
from src.model import create_model
from src.train import train, save_training_history
from src.evaluate import evaluate, plot_predictions, plot_training_history


def main():
    """主流程"""
    print("="*60)
    print("用电量预测 - MultiRegionLSTM")
    print("="*60)

    # 设置设备
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 1. 加载数据
    print("\n[1/5] 加载数据...")
    data_dict, region_scalers = load_and_preprocess_data()
    for region_id, df in data_dict.items():
        print(f"  区域 {region_id}: {len(df)} 条数据, "
              f"时间范围: {df['datetime'].min()} 至 {df['datetime'].max()}")

    # 2. 创建数据加载器
    print("\n[2/5] 创建数据加载器...")
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dict, region_scalers, batch_size=config.BATCH_SIZE
    )
    print(f"  训练集: {len(train_loader.dataset)} 样本")
    print(f"  验证集: {len(val_loader.dataset)} 样本")
    print(f"  测试集: {len(test_loader.dataset)} 样本")

    # 3. 创建模型
    print("\n[3/5] 创建模型...")
    model = create_model()
    print(model)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  模型参数量: {total_params:,}")

    # 4. 训练
    print("\n[4/5] 训练模型...")
    train_losses, val_losses = train(
        model, train_loader, val_loader,
        device=device,
        save_dir=config.OUTPUT_DIR
    )
    save_training_history(train_losses, val_losses, config.OUTPUT_DIR)
    plot_training_history(train_losses, val_losses, config.OUTPUT_DIR)

    # 5. 评估
    print("\n[5/5] 评估模型...")
    results, avg_mae, avg_rmse = evaluate(
        model, test_loader, region_scalers, device=device
    )
    plot_predictions(results, config.OUTPUT_DIR)

    print("\n" + "="*60)
    print("训练完成！")
    print(f"模型和结果保存在: {config.OUTPUT_DIR}")
    print("="*60)

    return model, results


if __name__ == "__main__":
    main()
