# 基于 ResNet-18 的 CIFAR-100 图像分类与可解释性分析

本项目使用适配小图像的 ResNet-18 网络对 CIFAR-100 数据集进行 100 类图像分类，并提供 Grad-CAM 可解释性分析。训练完成后可将模型打包为独立的 exe 文件，在无 GPU 的电脑上通过 GUI 界面进行图像分类推理。

## 项目结构

```
dlshiyan/
├── cifar-100-python/               # CIFAR-100 数据集
│   ├── train                        # 训练集 (50000 张)
│   ├── test                         # 测试集 (10000 张)
│   └── meta                         # 标签元信息 (100 个细分类)
├── code/                            # 源代码目录
│   ├── config.py                    # 配置文件（数据集路径、超参数等）
│   ├── dataset.py                   # 数据集加载与预处理
│   ├── model.py                     # ResNet-18 模型定义
│   ├── train.py                     # 训练脚本
│   ├── evaluate.py                  # 评估与 Grad-CAM 可解释性分析
│   ├── inference_gui.py             # GUI 推理程序（打包为 exe 的主程序）
│   ├── build_exe.py                 # 一键打包 exe 脚本
│   └── requirements.txt             # Python 依赖列表
├── output/                          # 训练输出（自动生成）
│   ├── checkpoints/                 # 模型权重
│   │   ├── best_model.pth           # 最佳模型
│   │   └── latest.pth               # 最新断点（用于续训）
│   ├── logs/                        # TensorBoard 日志
│   ├── results/                     # 评估结果
│   │   ├── classification_report.txt
│   │   ├── confusion_matrix.png
│   │   └── gradcam/                 # Grad-CAM 热力图
│   └── label_names.txt              # 类别标签名
└── README.md
```

## 环境依赖

- Python 3.8+
- PyTorch >= 2.0
- torchvision
- numpy
- Pillow
- matplotlib
- scikit-learn
- tensorboard
- pyinstaller（仅打包 exe 时需要）

安装依赖：

```bash
pip install -r code/requirements.txt
```

## 快速开始

### 1. 修改数据集路径

编辑 `code/config.py`，将 `DATA_DIR` 修改为 `cifar-100-python` 文件夹所在的**父目录**的绝对路径：

```python
DATA_DIR = r"/your/path/to/data"   # 例如 /root/autodl-tmp/dl
```

程序会自动拼接为 `DATA_DIR/cifar-100-python/` 来定位数据集。

### 2. 训练模型

```bash
cd code
python train.py
```

- 默认训练 200 轮，使用 SGD 优化器 + MultiStepLR 学习率调度
- 支持**断点续训**：若训练中断，重新运行 `train.py` 即可自动恢复
- 训练过程中的最佳模型自动保存至 `output/checkpoints/best_model.pth`

查看训练曲线：

```bash
tensorboard --logdir output/logs
```

### 3. 评估与可解释性分析

```bash
python evaluate.py
```

输出内容：

| 输出文件 | 说明 |
|---------|------|
| `output/results/classification_report.txt` | Top-1/Top-5 准确率、各类别精确率/召回率/F1 |
| `output/results/confusion_matrix.png` | 100×100 混淆矩阵热力图 |
| `output/results/gradcam/gradcam_*.png` | Grad-CAM 可视化（原图、热力图、叠加图 + Top-5 预测） |

### 4. 打包为 exe 文件

```bash
pip install pyinstaller   # 如未安装
python build_exe.py
```

生成的 exe 文件位于 `dist_exe/CIFAR100_Classifier.exe`，特点：

- **无需 GPU**，纯 CPU 推理
- **无需安装 Python**，双击即可运行
- 内置模型权重和类别标签
- 图形界面操作：选择图片 → 显示 Top-10 分类结果与置信度

### 一键执行（训练 + 评估 + 打包）

```bash
python train.py && python evaluate.py && python build_exe.py
```

## 模型说明

采用针对 32×32 小图像优化的 ResNet-18 架构：

- **首层卷积**：3×3 卷积核，stride=1，padding=1（标准 ResNet 使用 7×7，stride=2）
- **去掉初始 MaxPooling**：避免在小尺寸图像上过度降采样
- **其余结构**：与标准 ResNet-18 一致（4 个残差层，每层 2 个 BasicBlock）
- **全局平均池化 + 全连接层**：输出 100 个类别的预测

## 训练策略

| 参数 | 值 |
|------|-----|
| 优化器 | SGD (momentum=0.9, weight_decay=5e-4) |
| 初始学习率 | 0.1 |
| 学习率调度 | MultiStepLR (milestones=[60, 120, 160], gamma=0.2) |
| 批大小 | 128 |
| 训练轮数 | 200 |
| 数据增强 | RandomCrop(32, padding=4) + RandomHorizontalFlip |

## 可解释性分析 (Grad-CAM)

Grad-CAM（Gradient-weighted Class Activation Mapping）通过计算目标类别对最后一个卷积层特征图的梯度权重，生成类激活热力图，直观展示模型关注图像的哪些区域来做出分类决策。

每张 Grad-CAM 可视化包含：
- **原始图像**：带真实标签
- **Grad-CAM 热力图**：带预测标签，红色区域为模型高关注区域
- **叠加图**：热力图与原图的融合
- **Top-5 预测**：前 5 个最可能的类别及置信度
