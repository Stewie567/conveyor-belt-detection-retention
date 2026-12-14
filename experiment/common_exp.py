# -*- coding: utf-8 -*-
"""
common_exp.py — 输送带检测可靠性实验 共享模块

论文: P_D = f(q, rho_b)  ->  v_max
本轮: 固定 detector + Test 集受控退化实验

核心纪律:
  - detector 权重在所有 28 个条件下完全固定 (last.pt)
  - 退化只施加于 Test
  - 所有 GT normalized 坐标不变
  - q 必须使用 effective sampling size: q_eff = alpha * q_original
"""
from __future__ import annotations

import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml

# ============================================================
# 路径
# ============================================================
ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / 'dataset'
DATA_YAML = DATASET_ROOT / "data.yaml"

EXP_ROOT = ROOT / 'work'
BASELINE_DIR = EXP_ROOT / "baseline_model"
RESULTS_DIR = EXP_ROOT / "results"
COND_DIR = EXP_ROOT / "condition_summaries"
VIS_DIR = EXP_ROOT / "visual_checks"
MONTAGE_DIR = VIS_DIR / "degradation_montages"
PLOT_DIR = VIS_DIR / "plots"
SCRIPT_DIR = EXP_ROOT / "scripts"

PRETRAINED = ROOT / 'weights' / 'yolo11n.pt'

# ============================================================
# 类别定义 (与 v2_strict data.yaml 严格一致)
# ============================================================
CLASS_NAMES = {0: "foreign", 1: "block", 2: "hole", 3: "crack"}

# 主建模类别 / 次要鲁棒性类别  
PRIMARY_CLASSES = ("foreign", "hole", "crack")
SECONDARY_CLASSES = ("block",)

MODELING_INCLUDE = {
    "foreign": True,
    "hole": True,
    "crack": True,
    "block": False,   # 外观高度同质, 不承担严格 physical-target reliability modeling
}

# ============================================================
# 实验参数
# ============================================================
SEED = 42

IMGSZ = 640
EPOCHS = 100

# 固定的推理门限 (禁止用 Test 调参)
CONF_THRESHOLD = 0.25
IOU_MATCH_THRESHOLD = 0.50

# 空间降采样比例
ALPHAS = (1.00, 0.75, 0.50, 0.35)

# 运动模糊核长度 (单位: effective low-resolution pixel)
BLUR_PX = (0, 2, 4, 6, 8, 10, 12)

# 运动模糊方向:
#   经全量 222 张 test 图测绘 (10_motion_axis_survey.py) 确认为近似竖直。
#   判据: 结构张量法 (structure tensor) 圆统计均值 92.0 deg, 集中度 R=0.969,
#         98.6% 的图落在 90deg +/- 20deg 内。
#   注: Gabor 滤波法在同批图上给出 ~2-5 deg, 因其响应被画面横向特征
#       (皮带横撑/机架/边框) 主导, 经逐图人工目视标注比对后判定 Gabor 不可靠。
#   => 全实验统一使用 90.0 deg, 不对单图自适应改变。
MOTION_BLUR_ANGLE_DEG = 90.0
MOTION_BLUR_ANGLE_SOURCE = (
    "survey of all 222 test images via structure tensor "
    "(circular mean 92.0 deg, R=0.969, 98.6% within +/-20 deg of 90); "
    "Gabor method rejected after per-image visual annotation review"
)

# ============================================================
# 预处理常量
# ============================================================
DOWNSAMPLE_INTERP = "INTER_AREA"
UPSAMPLE_INTERP = "INTER_LINEAR"
BORDER_MODE = "BORDER_REFLECT"


# ============================================================
# 可复现性
# ============================================================
def set_seed(seed: int = SEED) -> None:
    """全链路固定随机种子。"""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        # deterministic
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except Exception:
        pass


# ============================================================
# condition_id 命名  (: 可读命名)
# ============================================================
def make_condition_id(alpha: float, blur_px: int) -> str:
    """a100_b00 / a075_b02 / a035_b12 ..."""
    a = int(round(alpha * 100))
    return f"a{a:03d}_b{blur_px:02d}"


def list_conditions():
    """返回 28 个条件的 (condition_id, alpha, blur_px)，顺序固定。"""
    out = []
    for a in ALPHAS:
        for b in BLUR_PX:
            out.append((make_condition_id(a, b), a, b))
    return out


# ============================================================
# I/O 工具
# ============================================================
def save_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=str)


def read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_csv(rows, path, fieldnames=None) -> None:
    """utf-8-sig 便于 Excel 直接打开。"""
    import csv

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8-sig")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def ensure_dirs() -> None:
    for d in (BASELINE_DIR, RESULTS_DIR, COND_DIR, VIS_DIR, MONTAGE_DIR, PLOT_DIR, SCRIPT_DIR):
        d.mkdir(parents=True, exist_ok=True)


# ============================================================
# 几何工具
# ============================================================
def xywhn_to_xyxy(xc, yc, w, h, img_w, img_h):
    """YOLO normalized (xc,yc,w,h) -> absolute xyxy."""
    x1 = (xc - w / 2.0) * img_w
    y1 = (yc - h / 2.0) * img_h
    x2 = (xc + w / 2.0) * img_w
    y2 = (yc + h / 2.0) * img_h
    return x1, y1, x2, y2


def iou_xyxy(a, b) -> float:
    """单个 box 的 IoU。a,b = (x1,y1,x2,y2)"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


# ============================================================
# 读取 GT 标签
# ============================================================
def read_label_file(label_path):
    """返回 [(cls_id, xc, yc, w, h), ...]，跳过空行。"""
    rows = []
    p = Path(label_path)
    if not p.exists():
        return rows
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        rows.append((int(float(parts[0])),
                     float(parts[1]), float(parts[2]),
                     float(parts[3]), float(parts[4])))
    return rows


def get_test_split():
    """返回 test split 的 [(image_name, image_path, label_path), ...] 按名称排序。"""
    img_dir = DATASET_ROOT / "images" / "test"
    lbl_dir = DATASET_ROOT / "labels" / "test"
    items = []
    for img in sorted(img_dir.glob("*.jpg")):
        lbl = lbl_dir / (img.stem + ".txt")
        items.append((img.name, img, lbl))
    return items


def load_split_per_image():
    """读取 v2_strict 的逐图划分表，用于回填 super_group_id / scene_group_id。"""
    import csv

    p = DATASET_ROOT / "analysis" / "split_per_image.csv"
    out = {}
    with open(p, "r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out[r["image_name"]] = {
                "scene_group_id": r.get("scene_group_id", ""),
                "super_group_id": r.get("super_group_id", ""),
                "split": r.get("split", ""),
            }
    return out


def write_experiment_config(extra=None):
    """写出 experiment_config.yaml"""
    cfg = {
        "experiment": "belt_reliability_controlled_degradation_v1",
        "principle": "DETECTOR MUST REMAIN FIXED during all controlled degradation experiments",
        "dataset": {
            "root": str(DATASET_ROOT),
            "data_yaml": str(DATA_YAML),
            "split_source": "belt_reliability_dataset_v2_strict (frozen, physical-target isolated)",
            "train_images": 1489,
            "val_images": 541,
            "test_images": 222,
            "classes": CLASS_NAMES,
            "repartitioned": False,
        },
        "detector": {
            "model": "yolo11n",
            "pretrained_weights": str(PRETRAINED),
            "imgsz": IMGSZ,
            "epochs": EPOCHS,
            "seed": SEED,
            "deterministic": True,
            "device": "cuda:0",
            "weights_used_for_degradation": "last.pt",
            "reason_using_last": (
                "Validation set contains NO hole class. Selecting best.pt by val fitness "
                "would systematically ignore hole. Therefore last.pt is frozen as the "
                "single detector for all 28 degradation conditions."
            ),
            "saved": ["best.pt", "last.pt"],
        },
        "training_augmentation": {
            "hsv_h": 0, "hsv_s": 0, "hsv_v": 0,
            "degrees": 0, "translate": 0, "scale": 0,
            "shear": 0, "perspective": 0,
            "flipud": 0, "fliplr": 0,
            "mosaic": 0, "mixup": 0, "copy_paste": 0,
            "no_motion_blur": True,
            "no_gaussian_blur": True,
            "no_noise": True,
            "no_synthetic_degradation": True,
            "letterbox_allowed": True,
        },
        "matching": {
            "confidence_threshold": CONF_THRESHOLD,
            "iou_matching_threshold": IOU_MATCH_THRESHOLD,
            "strategy": "class-aware one-to-one greedy matching by IoU (descending)",
            "constraint": "one prediction -> at most one GT; one GT -> at most one prediction",
            "thresholds_tuned_on_test": False,
        },
        "degradation": {
            "applied_to": "test split only",
            "not_applied_to": ["train", "val"],
            "alphas": list(ALPHAS),
            "blur_px_levels": list(BLUR_PX),
            "num_conditions": len(ALPHAS) * len(BLUR_PX),
            "pipeline_order": [
                "1. downsample original 640x640 to round(640*alpha) via INTER_AREA",
                "2. apply 1D normalized linear motion PSF of length b on low-res grid",
                "3. upsample back to 640x640 via INTER_LINEAR",
                "4. run FIXED YOLO detector (last.pt)",
            ],
            "gt_coordinates_unchanged": True,
            "q_definition": "q_eff = alpha * q_original (effective sampling size, NOT upsampled bbox size)",
            "q_variants": {
                "q_geo": "sqrt(w_px * h_px)",
                "q_min": "min(w_px, h_px)",
                "q_max": "max(w_px, h_px)",
            },
            "resampling": {
                "downsample": "cv2.INTER_AREA",
                "upsample": "cv2.INTER_LINEAR",
            },
            "motion_blur": {
                "type": "1D normalized linear PSF (motion blur, NOT Gaussian)",
                "kernel_length_unit": "effective low-resolution pixel",
                "kernel_sum": 1.0,
                "identity_when_b_zero": True,
                "implementation": "cv2.filter2D",
                "border_mode": "BORDER_REFLECT",
                "angle_deg": MOTION_BLUR_ANGLE_DEG,
                "angle_source": MOTION_BLUR_ANGLE_SOURCE,
                "angle_fixed_globally": True,
                "per_image_angle_change": False,
                "gaussian_blur_used": False,
                "noise_added": False,
            },
        },
        "rho_definition": {
            "rho_geo": "b / q_geo_eff",
            "rho_min": "b / q_min_eff",
            "b_zero_gives_rho_zero": True,
            "no_artificial_clipping": True,
        },
        "modeling": {
            "primary_classes": list(PRIMARY_CLASSES),
            "secondary_robustness_classes": list(SECONDARY_CLASSES),
            "modeling_include": MODELING_INCLUDE,
            "primary_classes_recall_excludes_block": True,
            "analysis_subsets": {
                "all_gt": "all GT instances (main P_D analysis)",
                "clean_detected": "only GT with clean_detected=1 (degradation failure analysis)",
            },
        },
        "statistics": {
            "resampling_unit_for_bootstrap": "super_group_id (NOT individual image)",
        },
        "reproducibility": {
            "random_seed": SEED,
            "numpy_seed": SEED,
            "torch_manual_seed": SEED,
            "torch_cuda_manual_seed_all": SEED,
        },
        "not_executed_this_round": [
            "Logistic Regression final model",
            "bootstrap confidence interval",
            "v_max optimization",
            "paper writing",
            "detector retraining / fine-tuning / test-time adaptation",
        ],
    }
    if extra:
        cfg.update(extra)
    out = EXP_ROOT / "experiment_config.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    return out


if __name__ == "__main__":
    ensure_dirs()
    set_seed()
    print("EXPERIMENT_ROOT:", EXP_ROOT)
    print("DATASET_ROOT   :", DATASET_ROOT)
    print("conditions     :", len(list_conditions()))
    for cid, a, b in list_conditions()[:5]:
        print("  ", cid, a, b)
    test_items = get_test_split()
    print("test images    :", len(test_items))
