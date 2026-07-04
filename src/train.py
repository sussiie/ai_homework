"""
训练模块 - 用电量预测
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import os
import config
from src.model import create_model


def train_epoch(model, train_loader, criterion, optimizer, device):
    """训练一个epoch"""
    model.train()
    total_loss = 0
    num_batches = 0

    for batch in train_loader:
        inputs, targets, region_ids = batch
        inputs = inputs.to(device)
        targets = targets.to(device)
        region_ids = region_ids.squeeze().to(device)

        optimizer.zero_grad()
        outputs = model(inputs, region_ids)
        loss = criterion(outputs, targets)
        loss.backward()

        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def validate(model, val_loader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0
    num_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            inputs, targets, region_ids = batch
            inputs = inputs.to(device)
            targets = targets.to(device)
            region_ids = region_ids.squeeze().to(device)

            outputs = model(inputs, region_ids)
            loss = criterion(outputs, targets)

            total_loss += loss.item()
            num_batches += 1

    return total_loss / num_batches


def train(model, train_loader, val_loader, epochs=None, patience=None,
          learning_rate=None, weight_decay=None, device=None, save_dir=None):
    """
    完整训练流程

    Args:
        model: 模型实例
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        epochs: 最大训练轮数
        patience: 早停耐心值
        learning_rate: 学习率
        weight_decay: 权重衰减
        device: 训练设备
        save_dir: 模型保存目录

    Returns:
        train_losses, val_losses: 训练历史
    """
    if epochs is None:
        epochs = config.MAX_EPOCHS
    if patience is None:
        patience = config.EARLY_STOPPING_PATIENCE
    if learning_rate is None:
        learning_rate = config.LEARNING_RATE
    if weight_decay is None:
        weight_decay = config.WEIGHT_DECAY
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if save_dir is None:
        save_dir = config.OUTPUT_DIR

    # 确保输出目录存在
    os.makedirs(save_dir, exist_ok=True)

    # 移动模型到设备
    model = model.to(device)

    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # 学习率调度
    scheduler = ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    # 早停
    best_val_loss = float('inf')
    patience_counter = 0
    best_model_state = None

    train_losses = []
    val_losses = []

    print(f"\n{'='*50}")
    print(f"开始训练 | 设备: {device}")
    print(f"最大轮次: {epochs} | 早停耐心: {patience}")
    print(f"{'='*50}\n")

    for epoch in range(1, epochs + 1):
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        # 验证
        val_loss = validate(model, val_loader, criterion, device)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # 学习率调度
        scheduler.step(val_loss)

        # 打印进度
        print(f"Epoch {epoch:3d}/{epochs} | "
              f"训练损失: {train_loss:.6f} | "
              f"验证损失: {val_loss:.6f}")

        # 早停检查
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
            print(f"  -> 新最佳验证损失: {best_val_loss:.6f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"\n早停触发！连续{patience}轮验证损失未下降。")
                break

    # 恢复最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # 保存模型
    model_path = os.path.join(save_dir, "best_model.pth")
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': {
            'input_size': config.INPUT_FEATURES,
            'hidden_size': config.HIDDEN_SIZE,
            'num_layers': config.NUM_LAYERS,
            'embedding_dim': config.EMBEDDING_DIM,
            'num_regions': config.NUM_REGIONS,
            'output_size': config.OUTPUT_WINDOW
        }
    }, model_path)
    print(f"\n最佳模型已保存至: {model_path}")

    return train_losses, val_losses


def save_training_history(train_losses, val_losses, save_dir):
    """保存训练历史"""
    import json
    history = {
        "train_losses": train_losses,
        "val_losses": val_losses
    }
    path = os.path.join(save_dir, "training_history.json")
    with open(path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"训练历史已保存至: {path}")
