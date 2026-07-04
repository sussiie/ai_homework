"""快速生成图片脚本（不重新训练）"""
import torch
import json
import os
import config
from src.dataset import load_and_preprocess_data, create_dataloaders
from src.model import create_model
from src.evaluate import evaluate, plot_predictions, plot_training_history

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备: {device}")

    # 加载数据和模型
    print("[1/3] 加载数据和模型...")
    data_dict, region_scalers = load_and_preprocess_data()
    train_loader, val_loader, test_loader = create_dataloaders(
        data_dict, region_scalers, batch_size=config.BATCH_SIZE
    )

    model = create_model()
    checkpoint = torch.load(os.path.join(config.OUTPUT_DIR, "best_model.pth"), map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    print("模型加载成功")

    # 加载训练历史
    print("[2/3] 加载训练历史...")
    history_path = os.path.join(config.OUTPUT_DIR, "training_history.json")
    with open(history_path, 'r') as f:
        history = json.load(f)
    train_losses = history['train_losses']
    val_losses = history['val_losses']

    # 生成图片
    print("[3/3] 生成图片...")
    plot_training_history(train_losses, val_losses, config.OUTPUT_DIR)
    results, avg_mae, avg_rmse = evaluate(model, test_loader, region_scalers, device=device)
    plot_predictions(results, config.OUTPUT_DIR)

    print("\n图片生成完成！")

if __name__ == "__main__":
    main()
