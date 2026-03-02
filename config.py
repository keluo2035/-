"""
项目配置文件
只需修改 DATA_DIR 即可指向你的 cifar-100-python 数据集目录
"""

import os

# ==================== 数据集配置 ====================
# 修改此路径指向 cifar-100-python 文件夹所在的父目录
DATA_DIR = r"root/autodl-tmp/dl/"
CIFAR100_DIR = os.path.join(DATA_DIR, "cifar-100-python")

# ==================== 模型配置 ====================
MODEL_NAME = "resnet18"
NUM_CLASSES = 100
INPUT_SIZE = 32

# ==================== 训练配置 ====================
BATCH_SIZE = 128
NUM_EPOCHS = 200
LEARNING_RATE = 0.1
MOMENTUM = 0.9
WEIGHT_DECAY = 5e-4
LR_MILESTONES = [60, 120, 160]
LR_GAMMA = 0.2
NUM_WORKERS = 2

# ==================== 输出配置 ====================
OUTPUT_DIR = os.path.join(DATA_DIR, "output")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
LOG_DIR = os.path.join(OUTPUT_DIR, "logs")
RESULT_DIR = os.path.join(OUTPUT_DIR, "results")
BEST_MODEL_PATH = os.path.join(CHECKPOINT_DIR, "best_model.pth")
LABEL_NAMES_PATH = os.path.join(OUTPUT_DIR, "label_names.txt")

# ==================== 可解释性分析配置 ====================
GRADCAM_SAMPLES = 10
GRADCAM_OUTPUT_DIR = os.path.join(RESULT_DIR, "gradcam")

# 自动创建输出目录
for d in [OUTPUT_DIR, CHECKPOINT_DIR, LOG_DIR, RESULT_DIR, GRADCAM_OUTPUT_DIR]:
    os.makedirs(d, exist_ok=True)
