# -*- coding: utf-8 -*-
"""
01_train_baseline.py — 训练固定的 baseline detector (YOLO11n)

关键约束:
  - 预训练权重 yolo11n.pt (本地已存在, 不下载)
  - imgsz=640, epochs=100, seed=42, deterministic=True
  - 关闭全部干扰可靠性研究的增强: hsv/degrees/translate/scale/shear/perspective/flip/mosaic/mixup/copy_paste
  - 允许 letterbox 与正常 tensor 预处理
  - 同时保存 best.pt 与 last.pt, 但后续统一使用 last.pt
    (理由: Val 无 hole, best.pt 的 val fitness 会系统性忽略 hole)

用法:
  python 01_train_baseline.py
  python 01_train_baseline.py --gpu 0
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common_exp import (  # noqa: E402
    BASELINE_DIR, DATA_YAML, EPOCHS, EXP_ROOT, IMGSZ, PRETRAINED,
    RESULTS_DIR, SEED, ensure_dirs, set_seed,
)


def get_data_yaml():
    """
    返回可用于训练的 data.yaml 绝对路径。

    背景: v2_strict/data.yaml 使用 `path: .` 相对写法, 只在 cwd=数据集目录时有效。
    Generate a runtime dataset configuration in the working directory.
    """
    import yaml as _yaml

    from common_exp import CLASS_NAMES, DATASET_ROOT

    out = EXP_ROOT / "data_abs.yaml"
    cfg = {
        "path": str(DATASET_ROOT),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": CLASS_NAMES,
    }
    with open(out, "w", encoding="utf-8") as f:
        _yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="0", help="CUDA device id, e.g. 0  (use 'cpu' for CPU)")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=16, help="batch size; -1 for auto")
    ap.add_argument("--workers", type=int, default=0,
                    help="DataLoader workers. 0 = load in main process. "
                         "Windows 上 >0 会 spawn 子进程并各自加载 CUDA DLL, "
                         "本机页面文件不足时会触发 WinError 1455。")
    ap.add_argument("--amp", action="store_true", default=False,
                    help="启用 AMP。默认关闭: AMP 检查会额外拉取 yolo26n.pt 并增加内存压力。")
    args = ap.parse_args()

    ensure_dirs()
    set_seed(SEED)

    import torch
    from ultralytics import YOLO

    device = args.gpu
    if device != "cpu" and not torch.cuda.is_available():
        print("[FATAL] CUDA 不可用，但要求使用 GPU。")
        print("请检查 torch 是否为 CUDA 版本。")
        sys.exit(2)

    data_yaml = get_data_yaml()

    print("=" * 70)
    print(" BASELINE DETECTOR TRAINING  (YOLO11n)")
    print("=" * 70)
    print(f" pretrained        : {PRETRAINED}")
    print(f" data.yaml (v2)    : {DATA_YAML}   [只读, 未修改]")
    print(f" data.yaml (used)  : {data_yaml}")
    print(f" imgsz             : {IMGSZ}")
    print(f" epochs            : {args.epochs}")
    print(f" seed              : {SEED}")
    print(f" deterministic     : True")
    print(f" device            : {device}  ({torch.cuda.get_device_name(0) if torch.cuda.is_available() and device!='cpu' else 'CPU'})")
    print(f" batch             : {args.batch}")
    print(f" save dir          : {BASELINE_DIR}")
    print("=" * 70)

    if not PRETRAINED.exists():
        print(f"[FATAL] 预训练权重不存在: {PRETRAINED}")
        print("不要自动换成其他 YOLO 版本，停止并报告。")
        sys.exit(3)

    model = YOLO(str(PRETRAINED))

    # 全部干扰性增强置零 
    train_kwargs = dict(
        data=str(data_yaml),
        imgsz=IMGSZ,
        epochs=args.epochs,
        batch=args.batch,
        device=device,
        workers=args.workers,
        amp=args.amp,
        seed=SEED,
        deterministic=True,
        project=str(BASELINE_DIR.parent),
        name=BASELINE_DIR.name,
        exist_ok=True,
        verbose=True,
        plots=True,
        save=True,
        val=True,
        # ---- 增强归零 ----
        hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        degrees=0.0, translate=0.0, scale=0.0,
        shear=0.0, perspective=0.0,
        flipud=0.0, fliplr=0.0,
        mosaic=0.0, mixup=0.0, copy_paste=0.0,
        # 关闭 erasing / 其他空间扰动
        erasing=0.0,
        # 不用 autoanchor 干扰
        pretrained=True,
        optimizer="auto",
        cache=False,
    )

    t0 = time.time()
    results = model.train(**train_kwargs)
    dt = time.time() - t0

    print("\n" + "=" * 70)
    print(" 训练完成")
    print("=" * 70)
    print(f" 耗时: {dt/60:.1f} min")

    save_dir = Path(results.save_dir)
    print(f" save_dir: {save_dir}")

    # 复制关键产物到 baseline_model
    import shutil

    for fn in ("best.pt", "last.pt", "results.csv", "args.yaml"):
        src = save_dir / fn
        if src.exists():
            dst = BASELINE_DIR / fn
            try:
                if src.resolve() != dst.resolve():
                    shutil.copy2(src, dst)
                print(f"  [OK] {fn}")
            except Exception as e:
                print(f"  [WARN] 复制 {fn} 失败: {e}")

    # 训练结果曲线图
    for fn in ("results.png", "confusion_matrix.png", "confusion_matrix_normalized.png",
               "labels.jpg", "labels_correlogram.jpg", "train_batch0.jpg", "val_batch0_pred.jpg"):
        src = save_dir / fn
        if src.exists():
            try:
                shutil.copy2(src, RESULTS_DIR / fn)
            except Exception:
                pass

    # 记录最终路径
    from common_exp import save_json

    save_json({
        "pretrained": str(PRETRAINED),
        "save_dir": str(save_dir),
        "elapsed_min": round(dt / 60, 2),
        "best_pt": str(BASELINE_DIR / "best.pt"),
        "last_pt": str(BASELINE_DIR / "last.pt"),
        "weights_used_for_degradation": str(BASELINE_DIR / "last.pt"),
        "epochs": args.epochs,
        "imgsz": IMGSZ,
        "seed": SEED,
        "device": device,
        "batch": args.batch,
    }, RESULTS_DIR / "training_log.json")

    print("\n [IMPORTANT] 后续 controlled degradation 使用: last.pt")
    print(f"   -> {BASELINE_DIR / 'last.pt'}")


if __name__ == "__main__":
    main()
