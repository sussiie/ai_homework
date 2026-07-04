"""
配置文件 - 用电量预测项目
"""
import os

# ============== 路径配置 ==============
DATA_DIR = r"D:\ai_homework\data"
OUTPUT_DIR = r"D:\ai_homework\output"

# ============== 数据配置 ==============
REGIONS = ["r1", "r2", "r3", "r4", "r5"]
REGION_NAMES = ["东莞虎门", "越秀", "惠城", "曲江", "香洲"]  # 对应r1-r5

# 时间窗口
INPUT_WINDOW = 7 * 24   # 输入7天 × 24小时 = 168小时
OUTPUT_WINDOW = 3 * 24  # 输出3天 × 24小时 = 72小时

# 数据划分（按时间顺序）
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ============== 模型配置 ==============
HIDDEN_SIZE = 256
NUM_LAYERS = 2
EMBEDDING_DIM = 32
NUM_REGIONS = len(REGIONS)

# ============== 训练配置 ==============
BATCH_SIZE = 32
LEARNING_RATE = 0.001
MAX_EPOCHS = 100
EARLY_STOPPING_PATIENCE = 15
WEIGHT_DECAY = 1e-5

# ============== 特征配置 ==============
# 特征维度：(用电量归一化值, 星期几(0-6), 小时(0-23), 月份(1-12))
INPUT_FEATURES = 4
