# -*- coding: utf-8 -*-
"""
03_generate_degradation.py — 退化图预览生成 (不跑检测器)

用途:
  1. 在不依赖训练权重的前提下, 验证 28 条件的退化流水线是否正确
  2. 导出若干退化图供人工比对 (visual_checks/degradation_samples/)

的处理顺序在此脚本中被显式拆开展示:
    Original -> downsample -> motion blur(low-res) -> upsample
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common_exp import (ALPHAS, BLUR_PX, CLASS_NAMES, MONTAGE_DIR,  # noqa: E402
                        MOTION_BLUR_ANGLE_DEG, SEED, VIS_DIR, read_label_file,
                        set_seed)
from degrade_lib import degrade_image, vertical_motion_kernel  # noqa: E402
from eval_lib import iter_test_images  # noqa: E402
from match_lib import build_gt_records  # noqa: E402

SAMPLE_DIR = VIS_DIR / "degradation_samples"


def draw_gt(img, gts):
    vis = img.copy()
    for g in gts:
        x1, y1, x2, y2 = [int(round(v)) for v in g["xyxy"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, CLASS_NAMES[g["class_id"]], (x1, max(10, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3, help="使用几张 test 图做样本")
    ap.add_argument("--full-grid", action="store_true",
                    help="额外导出一张 4x7 全条件网格 (单图)")
    args = ap.parse_args()

    set_seed(SEED)
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

    items = iter_test_images()
    rng = np.random.RandomState(SEED)
    pick = rng.choice(len(items), size=min(args.n, len(items)), replace=False)
    sample = [items[i] for i in pick]
    print(f"抽样图片 (seed={SEED}): {sorted(pick.tolist())}")

    # ---------- 每张样本图: 逐条件导出 ----------
    n_written = 0
    for name, ip, lp, si in sample:
        img = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        h0, w0 = img.shape[:2]
        gts = build_gt_records(read_label_file(lp), w0, h0)
        stem = Path(name).stem[:40]
        for a in ALPHAS:
            for b in BLUR_PX:
                deg = degrade_image(img, a, b, MOTION_BLUR_ANGLE_DEG, target_size=w0)
                out = SAMPLE_DIR / f"{stem}__a{int(round(a*100)):03d}_b{b:02d}.jpg"
                cv2.imwrite(str(out), deg)
                n_written += 1
    print(f"导出 {n_written} 张退化图 -> {SAMPLE_DIR}")

    # ---------- 全条件网格 (第一张样本) ----------
    if args.full_grid:
        name, ip, lp, si = sample[0]
        img = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        h0, w0 = img.shape[:2]
        gts = build_gt_records(read_label_file(lp), w0, h0)
        tiles = []
        for a in ALPHAS:
            row = []
            for b in BLUR_PX:
                deg = degrade_image(img, a, b, MOTION_BLUR_ANGLE_DEG, target_size=w0)
                t = draw_gt(deg, gts)
                t = cv2.resize(t, (300, 300), interpolation=cv2.INTER_AREA)
                bar = np.zeros((26, 300, 3), dtype=np.uint8)
                cv2.putText(bar, f"a={a:.2f} b={b}", (5, 19),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
                tiles.append(np.vstack([bar, t]))
            row = np.hstack(tiles[-len(BLUR_PX):])
            rows = row if a == ALPHAS[0] else np.vstack([rows, row])
        out = MONTAGE_DIR / f"full_grid_28conditions_{Path(name).stem[:30]}.jpg"
        cv2.imwrite(str(out), rows)
        print(f"全条件网格 -> {out}")

    # ---------- 核可视化 ----------
    ks = []
    for b in BLUR_PX:
        k = vertical_motion_kernel(b)
        kv = (k / k.max() * 255).astype(np.uint8)
        sz = 160
        big = np.full((sz, sz), 40, dtype=np.uint8)
        if b > 0:
            K = cv2.resize(kv, (24, min(sz, b * 12)), interpolation=cv2.INTER_NEAREST)
            y0 = (sz - K.shape[0]) // 2
            big[y0:y0 + K.shape[0], (sz - 24) // 2:(sz + 24) // 2] = K
        big = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)
        cv2.putText(big, f"b={b}", (6, sz - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(big, f"sum={k.sum():.2f}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42,
                    (200, 255, 200), 1, cv2.LINE_AA)
        ks.append(big)
    out = VIS_DIR / "motion_psf_kernels.jpg"
    cv2.imwrite(str(out), np.hstack(ks))
    print(f"PSF 核可视化 -> {out}")


if __name__ == "__main__":
    main()
