"""
训练脚本
使用 ResNet-18 训练 CIFAR-100 分类器
支持断点续训、学习率调度、TensorBoard 日志
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter

import config
from dataset import get_dataloaders, load_meta, save_label_names
from model import build_resnet18


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (inputs, targets) in enumerate(loader):
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    avg_loss = running_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()

    avg_loss = running_loss / len(loader)
    accuracy = 100.0 * correct / total
    return avg_loss, accuracy


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 加载并保存标签名
    label_names = load_meta()
    save_label_names(label_names)
    print(f"CIFAR-100 共 {len(label_names)} 个类别")

    # 数据加载
    print("正在加载数据集...")
    train_loader, test_loader = get_dataloaders()
    print(f"训练集: {len(train_loader.dataset)} 张图片")
    print(f"测试集: {len(test_loader.dataset)} 张图片")

    # 模型
    model = build_resnet18().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {total_params:,}")

    # 损失函数与优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=config.LEARNING_RATE,
        momentum=config.MOMENTUM,
        weight_decay=config.WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=config.LR_MILESTONES,
        gamma=config.LR_GAMMA
    )

    # TensorBoard
    writer = SummaryWriter(config.LOG_DIR)

    # 断点续训
    start_epoch = 0
    best_acc = 0.0
    resume_path = os.path.join(config.CHECKPOINT_DIR, "latest.pth")
    if os.path.exists(resume_path):
        print("发现断点，正在恢复训练...")
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt['model'])
        optimizer.load_state_dict(ckpt['optimizer'])
        scheduler.load_state_dict(ckpt['scheduler'])
        start_epoch = ckpt['epoch'] + 1
        best_acc = ckpt['best_acc']
        print(f"从第 {start_epoch} 轮恢复, 当前最佳准确率: {best_acc:.2f}%")

    # 训练循环
    print(f"\n开始训练 (共 {config.NUM_EPOCHS} 轮)...")
    print("-" * 70)

    for epoch in range(start_epoch, config.NUM_EPOCHS):
        start_time = time.time()
        lr = optimizer.param_groups[0]['lr']

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()

        elapsed = time.time() - start_time

        print(f"Epoch [{epoch+1:3d}/{config.NUM_EPOCHS}] "
              f"LR: {lr:.4f} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% | "
              f"Test Loss: {test_loss:.4f} Acc: {test_acc:.2f}% | "
              f"Time: {elapsed:.1f}s")

        # TensorBoard 记录
        writer.add_scalars('Loss', {'train': train_loss, 'test': test_loss}, epoch)
        writer.add_scalars('Accuracy', {'train': train_acc, 'test': test_acc}, epoch)
        writer.add_scalar('Learning Rate', lr, epoch)

        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save({
                'model': model.state_dict(),
                'epoch': epoch,
                'accuracy': best_acc,
                'num_classes': config.NUM_CLASSES,
            }, config.BEST_MODEL_PATH)
            print(f"  >> 保存最佳模型 (准确率: {best_acc:.2f}%)")

        # 保存最新断点
        torch.save({
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'scheduler': scheduler.state_dict(),
            'epoch': epoch,
            'best_acc': best_acc,
        }, resume_path)

    writer.close()
    print("-" * 70)
    print(f"训练完成！最佳测试准确率: {best_acc:.2f}%")
    print(f"最佳模型已保存至: {config.BEST_MODEL_PATH}")


if __name__ == '__main__':
    main()
