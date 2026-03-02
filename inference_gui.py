"""
CIFAR-100 图像分类推理程序 (GUI)
可打包为 exe 文件，在没有 GPU 的电脑上运行
输入一张图片 → 输出可能的种类与置信度
"""

import os
import sys
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
import torch
import torch.nn.functional as F
import torchvision.transforms as transforms
import numpy as np


# ==================== 模型定义（内联，避免导入依赖） ====================

import torch.nn as nn


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, self.expansion * planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(self.expansion * planes)
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = F.relu(out)
        return out


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=100):
        super().__init__()
        self.in_planes = 64

        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(block(self.in_planes, planes, s))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = out.view(out.size(0), -1)
        out = self.linear(out)
        return out


# ==================== 资源路径（兼容 PyInstaller 打包） ====================

def resource_path(relative_path):
    """获取资源文件路径，兼容 PyInstaller 打包后的路径"""
    if hasattr(sys, '_MEIPASS'):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), relative_path)


# ==================== 推理引擎 ====================

class Classifier:
    def __init__(self):
        self.device = torch.device('cpu')
        self.model = None
        self.label_names = []
        self.transform = transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408),
                                 (0.2675, 0.2565, 0.2761)),
        ])

    def load(self):
        # 加载标签名
        label_path = resource_path("label_names.txt")
        if not os.path.exists(label_path):
            raise FileNotFoundError(f"标签文件未找到: {label_path}")
        with open(label_path, 'r', encoding='utf-8') as f:
            self.label_names = [line.strip() for line in f if line.strip()]

        # 加载模型
        model_path = resource_path("best_model.pth")
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件未找到: {model_path}")

        num_classes = len(self.label_names)
        self.model = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)
        ckpt = torch.load(model_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt['model'])
        self.model.eval()

    @torch.no_grad()
    def predict(self, image_path, top_k=10):
        img = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(img).unsqueeze(0).to(self.device)
        output = self.model(input_tensor)
        probs = F.softmax(output, dim=1).squeeze()

        top_probs, top_indices = probs.topk(top_k)
        results = []
        for prob, idx in zip(top_probs.numpy(), top_indices.numpy()):
            results.append((self.label_names[idx], float(prob) * 100))
        return results


# ==================== GUI 界面 ====================

class App:
    def __init__(self, root):
        self.root = root
        self.root.title("CIFAR-100 图像分类器")
        self.root.geometry("700x580")
        self.root.resizable(False, False)

        self.classifier = Classifier()
        self.photo = None

        self._build_ui()
        self._load_model()

    def _build_ui(self):
        # 标题
        title_frame = tk.Frame(self.root)
        title_frame.pack(pady=10)
        tk.Label(title_frame, text="CIFAR-100 图像分类器",
                 font=("Microsoft YaHei", 18, "bold")).pack()
        tk.Label(title_frame, text="基于 ResNet-18 | 支持 100 个类别",
                 font=("Microsoft YaHei", 10), fg="gray").pack()

        # 中间区域
        mid_frame = tk.Frame(self.root)
        mid_frame.pack(pady=5, fill=tk.X, padx=20)

        # 左侧：图片显示
        left_frame = tk.LabelFrame(mid_frame, text="输入图片", font=("Microsoft YaHei", 10))
        left_frame.pack(side=tk.LEFT, padx=(0, 10))

        self.image_label = tk.Label(left_frame, width=28, height=14,
                                     bg="#f0f0f0", relief=tk.SUNKEN)
        self.image_label.pack(padx=10, pady=10)

        # 右侧：结果显示
        right_frame = tk.LabelFrame(mid_frame, text="分类结果 (Top-10)",
                                     font=("Microsoft YaHei", 10))
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        columns = ("rank", "class", "confidence")
        self.tree = ttk.Treeview(right_frame, columns=columns, show="headings",
                                  height=12)
        self.tree.heading("rank", text="#")
        self.tree.heading("class", text="类别")
        self.tree.heading("confidence", text="置信度")
        self.tree.column("rank", width=30, anchor=tk.CENTER)
        self.tree.column("class", width=150, anchor=tk.W)
        self.tree.column("confidence", width=100, anchor=tk.CENTER)
        self.tree.pack(padx=5, pady=5, fill=tk.BOTH, expand=True)

        # 按钮区域
        btn_frame = tk.Frame(self.root)
        btn_frame.pack(pady=15)

        self.btn_select = tk.Button(btn_frame, text="选择图片", font=("Microsoft YaHei", 12),
                                     width=15, command=self.select_image)
        self.btn_select.pack(side=tk.LEFT, padx=10)

        self.btn_classify = tk.Button(btn_frame, text="开始分类", font=("Microsoft YaHei", 12),
                                       width=15, command=self.classify, state=tk.DISABLED)
        self.btn_classify.pack(side=tk.LEFT, padx=10)

        # 状态栏
        self.status_var = tk.StringVar(value="正在加载模型...")
        status_bar = tk.Label(self.root, textvariable=self.status_var,
                               bd=1, relief=tk.SUNKEN, anchor=tk.W,
                               font=("Microsoft YaHei", 9))
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        self.image_path = None

    def _load_model(self):
        try:
            self.classifier.load()
            self.status_var.set(f"模型加载完成 | {len(self.classifier.label_names)} 个类别")
        except Exception as e:
            messagebox.showerror("错误", f"模型加载失败:\n{e}")
            self.status_var.set("模型加载失败")

    def select_image(self):
        path = filedialog.askopenfilename(
            title="选择图片",
            filetypes=[
                ("图片文件", "*.png *.jpg *.jpeg *.bmp *.gif *.webp"),
                ("所有文件", "*.*"),
            ]
        )
        if path:
            self.image_path = path
            self._display_image(path)
            self.btn_classify.config(state=tk.NORMAL)
            self.status_var.set(f"已选择: {os.path.basename(path)}")

    def _display_image(self, path):
        img = Image.open(path).convert('RGB')
        img.thumbnail((200, 200))
        self.photo = ImageTk.PhotoImage(img)
        self.image_label.config(image=self.photo, width=200, height=200)

    def classify(self):
        if not self.image_path:
            return

        self.status_var.set("正在分类...")
        self.root.update()

        try:
            results = self.classifier.predict(self.image_path)

            for item in self.tree.get_children():
                self.tree.delete(item)

            for i, (name, conf) in enumerate(results):
                self.tree.insert("", tk.END, values=(i + 1, name, f"{conf:.2f}%"))

            self.status_var.set(f"分类完成 | 最可能: {results[0][0]} ({results[0][1]:.2f}%)")
        except Exception as e:
            messagebox.showerror("错误", f"分类失败:\n{e}")
            self.status_var.set("分类失败")


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == '__main__':
    main()
