"""
只重新生成图片（不训练）
"""
import torch
import config
from src.dataset import load_and_preprocess_data, create_dataloaders
from src.evaluate import evaluate, plot_predictions

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 加载数据和模型
print("[1/3] 加载数据...")
data_dict, region_scalers = load_and_preprocess_data()

print("[2/3] 加载模型...")
from src.model import create_model
model = create_model()
checkpoint = torch.load(r"D:\ai_homework\output\best_model.pth", map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model = model.to(device)

# 创建数据加载器
_, _, test_loader = create_dataloaders(data_dict, region_scalers, batch_size=32)

# 评估并画图
print("[3/3] 生成图片...")
results, avg_mae, avg_rmse = evaluate(model, test_loader, region_scalers, device=device)
plot_predictions(results, config.OUTPUT_DIR)

print(f"\n完成！图片已用新区域名称重新生成")
