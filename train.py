#!/usr/bin/env python3
"""
YOLO 訓練腳本
整合資料準備、配置生成和模型訓練

使用方式：
    # 基本訓練 (使用預設參數)
    python train.py

    # 自訂參數訓練
    python train.py --model yolov11s.pt --epochs 50 --batch 8 --device cuda

    # 只執行資料分割
    python train.py --skip_train

    # 只執行驗證 (使用最新訓練的模型)
    python train.py --skip_train --validate

    # 自訂資料路徑
    python train.py --datapath /path/to/custom/data --train_pct 0.7

參數說明：
    --datapath: 自訂資料路徑 (預設: custom_data)
    --train_pct: 訓練資料比例 (預設: 0.8)
    --model: 預訓練模型名稱 (預設: yolov11s.pt)
    --epochs: 訓練輪數 (預設: 100)
    --imgsz: 圖片大小 (預設: 640)
    --batch: 批次大小 (預設: 16)
    --device: 訓練裝置 (預設: cuda)
    --skip_split: 跳過資料分割
    --skip_train: 跳過訓練
    --validate: 執行驗證

前置需求：
    - 安裝 ultralytics: pip install ultralytics
    - 準備 custom_data/classes.txt 檔案 (類別名稱列表)
    - 準備 custom_data/images/ 和 custom_data/labels/ 目錄
"""

import os
import sys
import argparse
import subprocess
from pathlib import Path


def run_data_split(datapath, train_pct=0.8):
    """運行資料分割腳本"""
    print("正在分割訓練和驗證資料...")
    cmd = [
        sys.executable,
        "train_val_split.py",
        "--datapath",
        datapath,
        "--train_pct",
        str(train_pct),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"資料分割失敗: {result.stderr}")
        return False
    print(result.stdout)
    return True


def generate_config():
    """生成配置檔案"""
    print("正在生成 data.yaml 配置檔案...")
    cmd = [sys.executable, "gen_config.py"]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"配置生成失敗: {result.stderr}")
        return False
    print(result.stdout)
    return True


def train_model(
    model_name="yolov11s.pt", epochs=100, imgsz=640, batch=16, device="cuda"
):
    """訓練 YOLO 模型"""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("請安裝 ultralytics: pip install ultralytics")
        return False

    print(f"開始訓練模型: {model_name}")
    print(f"訓練參數: epochs={epochs}, imgsz={imgsz}, batch={batch}, device={device}")

    # 載入模型
    model = YOLO(model_name)

    # 訓練模型
    results = model.train(
        data="data.yaml",
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project="runs/train",
        name="exp",
        exist_ok=True,
    )

    print("訓練完成！")
    return True


def validate_model(model_path=None):
    """驗證模型"""
    try:
        from ultralytics import YOLO
    except ImportError:
        print("請安裝 ultralytics: pip install ultralytics")
        return False

    if model_path is None:
        # 找到最新的訓練結果
        runs_dir = Path("runs/train")
        if runs_dir.exists():
            exp_dirs = [d for d in runs_dir.iterdir() if d.is_dir()]
            if exp_dirs:
                latest_exp = max(exp_dirs, key=lambda x: x.stat().st_mtime)
                weights_dir = latest_exp / "weights"
                best_pt = weights_dir / "best.pt"
                if best_pt.exists():
                    model_path = str(best_pt)
                else:
                    print("找不到 best.pt 檔案")
                    return False
            else:
                print("找不到訓練結果目錄")
                return False
        else:
            print("找不到 runs/train 目錄")
            return False

    print(f"正在驗證模型: {model_path}")
    model = YOLO(model_path)
    results = model.val(data="data.yaml")
    print("驗證完成！")
    return True


def main():
    parser = argparse.ArgumentParser(description="YOLO 訓練腳本")
    parser.add_argument(
        "--datapath", help="自訂資料路徑 (如果需要分割資料)", default="custom_data"
    )
    parser.add_argument(
        "--train_pct", type=float, default=0.8, help="訓練資料比例 (0.01-0.99)"
    )
    parser.add_argument("--model", default="yolov11s.pt", help="預訓練模型名稱")
    parser.add_argument("--epochs", type=int, default=60, help="訓練輪數")
    parser.add_argument("--imgsz", type=int, default=640, help="圖片大小")
    parser.add_argument("--batch", type=int, default=16, help="批次大小")
    parser.add_argument("--device", default="cuda", help="訓練裝置 (cpu/cuda)")
    parser.add_argument("--skip_split", action="store_true", help="跳過資料分割")
    parser.add_argument("--skip_train", action="store_true", help="跳過訓練")
    parser.add_argument("--validate", action="store_true", help="執行驗證")

    args = parser.parse_args()

    # 檢查必要檔案
    if not args.skip_split:
        if os.path.exists(args.datapath):
            if not run_data_split(args.datapath, args.train_pct):
                sys.exit(1)
        else:
            print(f"資料路徑 {args.datapath} 不存在，跳過資料分割")

    # 生成配置
    if not os.path.exists("data.yaml"):
        if not generate_config():
            sys.exit(1)
    else:
        print("data.yaml 已存在，跳過生成")

    # 訓練模型
    if not args.skip_train:
        if not train_model(
            args.model, args.epochs, args.imgsz, args.batch, args.device
        ):
            sys.exit(1)

    # 驗證模型
    if args.validate:
        validate_model()

    print("所有任務完成！")


if __name__ == "__main__":
    main()
