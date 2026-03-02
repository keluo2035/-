"""
将推理程序打包为 exe 文件
运行前请确保：
  1. 已训练好模型（output/checkpoints/best_model.pth 存在）
  2. 已生成标签文件（output/label_names.txt 存在）
  3. 已安装 PyInstaller: pip install pyinstaller
"""

import os
import sys
import shutil
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
DIST_DIR = os.path.join(SCRIPT_DIR, "dist_exe")

MODEL_PATH = os.path.join(OUTPUT_DIR, "checkpoints", "best_model.pth")
LABEL_PATH = os.path.join(OUTPUT_DIR, "label_names.txt")
MAIN_SCRIPT = os.path.join(SCRIPT_DIR, "inference_gui.py")


def check_files():
    """检查必需文件是否存在"""
    ok = True
    if not os.path.exists(MODEL_PATH):
        print(f"[错误] 模型文件不存在: {MODEL_PATH}")
        print("  请先运行 python train.py 训练模型")
        ok = False
    if not os.path.exists(LABEL_PATH):
        print(f"[错误] 标签文件不存在: {LABEL_PATH}")
        print("  请先运行 python train.py 生成标签文件")
        ok = False
    return ok


def build():
    if not check_files():
        sys.exit(1)

    print("=" * 60)
    print("  CIFAR-100 分类器 → EXE 打包工具")
    print("=" * 60)

    # PyInstaller 命令
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--onefile",
        "--windowed",
        "--name", "CIFAR100_Classifier",
        f"--add-data={MODEL_PATH};.",
        f"--add-data={LABEL_PATH};.",
        "--distpath", DIST_DIR,
        "--workpath", os.path.join(SCRIPT_DIR, "build_temp"),
        "--specpath", os.path.join(SCRIPT_DIR, "build_temp"),
        "--noconfirm",
        MAIN_SCRIPT,
    ]

    print("\n正在打包，这可能需要几分钟...")
    print(f"命令: {' '.join(cmd)}\n")

    result = subprocess.run(cmd, cwd=SCRIPT_DIR)

    if result.returncode == 0:
        exe_path = os.path.join(DIST_DIR, "CIFAR100_Classifier.exe")
        print("\n" + "=" * 60)
        print("  打包成功!")
        print(f"  EXE 文件位置: {exe_path}")
        size_mb = os.path.getsize(exe_path) / (1024 * 1024)
        print(f"  文件大小: {size_mb:.1f} MB")
        print("=" * 60)
        print("\n使用方法：双击 exe 文件即可运行")
        print("运行时选择一张图片，程序会输出分类结果和置信度")

        # 清理临时文件
        build_temp = os.path.join(SCRIPT_DIR, "build_temp")
        if os.path.exists(build_temp):
            shutil.rmtree(build_temp)
            print("\n已清理临时构建文件")
    else:
        print("\n[错误] 打包失败，请检查上面的错误信息")
        sys.exit(1)


if __name__ == '__main__':
    build()
