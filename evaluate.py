"""
模型评估与可解释性分析 (Grad-CAM)
- 输出分类报告与混淆矩阵
- 生成 Grad-CAM 热力图
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix

import config
from dataset import CIFAR100Dataset, get_transforms, load_meta
from model import build_resnet18


# ==================== Grad-CAM 实现 ====================

class GradCAM:
    """针对 ResNet 最后一个卷积层的 Grad-CAM"""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(self, input_tensor, target_class=None):
        self.model.eval()
        output = self.model(input_tensor)

        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot)

        weights = self.gradients.mean(dim=[2, 3], keepdim=True)  # GAP
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        # 归一化到 [0, 1]
        if cam.max() > 0:
            cam = cam / cam.max()

        return cam, target_class, output


def overlay_gradcam(image_np, cam, alpha=0.5):
    """将 Grad-CAM 热力图叠加到原图上"""
    from PIL import Image

    h, w = image_np.shape[:2]
    cam_resized = np.array(Image.fromarray(np.uint8(cam * 255)).resize((w, h))) / 255.0

    cmap = plt.cm.jet(cam_resized)[:, :, :3]
    overlay = (1 - alpha) * image_np / 255.0 + alpha * cmap
    overlay = np.clip(overlay, 0, 1)
    return overlay, cam_resized


# ==================== 评估函数 ====================

@torch.no_grad()
def full_evaluation(model, test_loader, device, label_names):
    """完整评估：准确率、Top-5 准确率、分类报告"""
    model.eval()
    all_preds = []
    all_labels = []
    correct_top5 = 0
    total = 0

    for inputs, targets in test_loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)

        _, predicted = outputs.max(1)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(targets.cpu().numpy())

        _, top5_pred = outputs.topk(5, 1, True, True)
        total += targets.size(0)
        correct_top5 += top5_pred.eq(targets.view(-1, 1).expand_as(top5_pred)).sum().item()

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    top1_acc = 100.0 * (all_preds == all_labels).sum() / len(all_labels)
    top5_acc = 100.0 * correct_top5 / total

    print(f"\nTop-1 准确率: {top1_acc:.2f}%")
    print(f"Top-5 准确率: {top5_acc:.2f}%")

    report = classification_report(all_labels, all_preds,
                                   target_names=label_names,
                                   output_dict=False, zero_division=0)
    report_path = os.path.join(config.RESULT_DIR, "classification_report.txt")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(f"Top-1 Accuracy: {top1_acc:.2f}%\n")
        f.write(f"Top-5 Accuracy: {top5_acc:.2f}%\n\n")
        f.write(report)
    print(f"分类报告已保存至: {report_path}")

    # 混淆矩阵（保存为图片）
    cm = confusion_matrix(all_labels, all_preds)
    fig, ax = plt.subplots(figsize=(20, 20))
    im = ax.imshow(cm, cmap='Blues')
    ax.set_title('Confusion Matrix (CIFAR-100)', fontsize=16)
    ax.set_xlabel('Predicted', fontsize=12)
    ax.set_ylabel('True', fontsize=12)
    plt.colorbar(im)
    plt.tight_layout()
    cm_path = os.path.join(config.RESULT_DIR, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"混淆矩阵已保存至: {cm_path}")

    return top1_acc, top5_acc


def generate_gradcam_samples(model, device, label_names):
    """对测试集样本生成 Grad-CAM 可视化"""
    _, test_transform = get_transforms()
    test_dataset = CIFAR100Dataset(split='test', transform=test_transform)

    # 同时保留未归一化的原图用于可视化
    raw_dataset = CIFAR100Dataset(split='test', transform=None)

    grad_cam = GradCAM(model, model.layer4)

    np.random.seed(42)
    indices = np.random.choice(len(test_dataset), config.GRADCAM_SAMPLES, replace=False)

    print(f"\n生成 Grad-CAM 可视化 ({config.GRADCAM_SAMPLES} 张)...")

    for i, idx in enumerate(indices):
        img_tensor, label = test_dataset[idx]
        raw_img = raw_dataset[idx][0]  # PIL Image
        raw_img_np = np.array(raw_img)

        input_tensor = img_tensor.unsqueeze(0).to(device)
        cam, pred_class, output = grad_cam.generate(input_tensor)

        probs = F.softmax(output, dim=1)
        top5_probs, top5_indices = probs.topk(5, dim=1)
        top5_probs = top5_probs.squeeze().cpu().numpy()
        top5_indices = top5_indices.squeeze().cpu().numpy()

        overlay, cam_resized = overlay_gradcam(raw_img_np, cam)

        fig, axes = plt.subplots(1, 3, figsize=(12, 4))

        axes[0].imshow(raw_img_np)
        axes[0].set_title(f"Original\nTrue: {label_names[label]}", fontsize=10)
        axes[0].axis('off')

        axes[1].imshow(cam_resized, cmap='jet')
        axes[1].set_title(f"Grad-CAM\nPred: {label_names[pred_class]}", fontsize=10)
        axes[1].axis('off')

        axes[2].imshow(overlay)
        axes[2].set_title("Overlay", fontsize=10)
        axes[2].axis('off')

        top5_text = "\n".join([f"{label_names[top5_indices[j]]}: {top5_probs[j]*100:.1f}%"
                               for j in range(5)])
        fig.text(0.98, 0.5, f"Top-5:\n{top5_text}", fontsize=9,
                 verticalalignment='center', fontfamily='monospace',
                 bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        plt.tight_layout(rect=[0, 0, 0.82, 1])
        save_path = os.path.join(config.GRADCAM_OUTPUT_DIR, f"gradcam_{i+1}.png")
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"  [{i+1}/{config.GRADCAM_SAMPLES}] 真实: {label_names[label]}, "
              f"预测: {label_names[pred_class]}, 置信度: {probs[0, pred_class]*100:.1f}%")

    print(f"Grad-CAM 结果已保存至: {config.GRADCAM_OUTPUT_DIR}")


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    label_names = load_meta()

    # 加载最佳模型
    if not os.path.exists(config.BEST_MODEL_PATH):
        print(f"错误：未找到训练好的模型 {config.BEST_MODEL_PATH}")
        print("请先运行 train.py 训练模型")
        return

    model = build_resnet18()
    ckpt = torch.load(config.BEST_MODEL_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt['model'])
    model.to(device)
    print(f"已加载模型 (训练准确率: {ckpt['accuracy']:.2f}%)")

    # 完整评估
    from torch.utils.data import DataLoader
    _, test_transform = get_transforms()
    test_dataset = CIFAR100Dataset(split='test', transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE,
                             shuffle=False, num_workers=config.NUM_WORKERS)
    full_evaluation(model, test_loader, device, label_names)

    # Grad-CAM 可解释性分析
    generate_gradcam_samples(model, device, label_names)

    print("\n评估完成！")


if __name__ == '__main__':
    main()
