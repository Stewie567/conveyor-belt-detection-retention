# -*- coding: utf-8 -*-
"""
04_run_controlled_inference.py — 28 条件受控退化实验 (主引擎)

核心纪律:
  - 使用同一个 last.pt, 所有条件共用 (theta = constant)
  - 退化只施加于 Test (222 张)
  - 处理顺序固定: downsample -> motion blur(低分辨率网格) -> upsample -> 推理
  - GT 坐标不变; q 使用 effective sampling size (q_eff = alpha * q_original)
  - 生成 instance_results.csv (每个 GT x 每个条件 一行)

条件数: 4 alpha x 7 blur = 28
总行数: 28 x (test GT 总数)

用法:
  python 04_run_controlled_inference.py --weights ../baseline_model/last.pt
  python 04_run_controlled_inference.py --dry-run     # 只处理 1 张图 x 2 条件, 用于冒烟
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

from common_exp import (ALPHAS, BLUR_PX, BLUR_PX as BLUR_LEVELS, MOTION_BLUR_ANGLE_DEG,  # noqa: E402
                        EXP_ROOT, RESULTS_DIR, MODELING_INCLUDE, PRIMARY_CLASSES,
                        ensure_dirs, list_conditions, save_csv, save_json, set_seed)
from eval_lib import evaluate_one_image, iter_test_images, load_yolo  # noqa: E402

INSTANCE_CSV = EXP_ROOT / "instance_results.csv"

INSTANCE_FIELDS = [
    "image_name", "super_group_id", "scene_group_id",
    "class_id", "class_name", "modeling_include", "is_primary_class",
    "gt_id",
    "gt_x_center", "gt_y_center", "gt_w_norm", "gt_h_norm",
    "w_px_original", "h_px_original",
    "q_geo_original", "q_min_original", "q_max_original",
    "alpha", "effective_image_size",
    "q_geo_eff", "q_min_eff", "q_max_eff",
    "blur_px", "blur_angle_deg",
    "rho_geo", "rho_min",
    "condition_id",
    "detected", "matched_pred_conf", "matched_iou",
    "matched_pred_x1", "matched_pred_y1", "matched_pred_x2", "matched_pred_y2",
    "num_predictions_same_class", "num_predictions_total",
    "clean_detected", "analysis_subset_all_gt",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(EXP_ROOT / "baseline_model" / "last.pt"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--dry-run", action="store_true",
                    help="只跑 1 张图 x (a100_b00, a050_b08) 用于冒烟验证")
    ap.add_argument("--out", default=str(INSTANCE_CSV))
    args = ap.parse_args()

    ensure_dirs()
    set_seed()

    weights = Path(args.weights)
    if not weights.exists():
        print(f"[FATAL] 权重不存在: {weights}")
        print("Place the release checkpoint in weights/last.pt and pass --weights weights/last.pt.")
        sys.exit(2)

    print("=" * 78)
    print(" CONTROLLED DEGRADATION EXPERIMENT  (28 conditions, FIXED detector)")
    print("=" * 78)
    print(f" weights            : {weights}")
    print(f" weights sha256     : ", end="")
    import hashlib
    h = hashlib.sha256(weights.read_bytes()).hexdigest()
    print(h)
    print(f" blur angle (deg)   : {MOTION_BLUR_ANGLE_DEG}  (fixed globally)")
    print(f" alphas             : {list(ALPHAS)}")
    print(f" blur_px levels     : {list(BLUR_PX)}")
    print(f" num conditions     : {len(list_conditions())}")
    print("=" * 78)

    conditions = list_conditions()
    test_items = iter_test_images()
    print(f" test images        : {len(test_items)}")

    if args.dry_run:
        test_items = test_items[:1]
        conditions = [c for c in conditions if c[0] in ("a100_b00", "a050_b08")]
        print(f" [DRY RUN] images={len(test_items)} conditions={len(conditions)}")

    model = load_yolo(weights, device=args.device)

    all_rows = []
    cond_index = {}     # condition_id -> {"alpha","blur_px","n_gt":0}
    t_start = time.time()

    # 先跑 clean baseline (a100_b00), 记录 clean_detected 供回填
    clean_key = "a100_b00"
    clean_flags = {}    # (image_name, gt_id) -> 0/1

    for ci, (cid, alpha, b) in enumerate(conditions, 1):
        t0 = time.time()
        n_gt_c = 0
        n_det_c = 0
        for ii, (name, ip, lp, si) in enumerate(test_items, 1):
            rows = evaluate_one_image(
                model=model, img_path=ip, label_path=lp,
                alpha=alpha, blur_px=b, angle_deg=MOTION_BLUR_ANGLE_DEG,
                condition_id=cid, meta_row=None, split_info=si,
                device=args.device,
            )
            n_gt_c += len(rows)
            n_det_c += sum(r["detected"] for r in rows)

            if cid == clean_key:
                for r in rows:
                    clean_flags[(r["image_name"], r["gt_id"])] = r["detected"]

            all_rows.extend(rows)

        dt = time.time() - t0
        rec = 0.0 if n_gt_c == 0 else n_det_c / n_gt_c
        cond_index[cid] = {"alpha": alpha, "blur_px": b,
                           "n_gt": n_gt_c, "n_detected": n_det_c, "recall": rec}
        print(f" [{ci:2d}/{len(conditions)}] {cid}  alpha={alpha:.2f} b={b:2d}  "
              f"GT={n_gt_c:5d}  det={n_det_c:5d}  recall={rec:.4f}  ({dt:.1f}s)")

    # ---- 回填 clean_detected ----
    n_missing = 0
    for r in all_rows:
        key = (r["image_name"], r["gt_id"])
        v = clean_flags.get(key)
        if v is None:
            n_missing += 1
            r["clean_detected"] = ""
        else:
            r["clean_detected"] = v

    # 数值格式化 (便于阅读)
    for r in all_rows:
        for k in ("gt_x_center", "gt_y_center", "gt_w_norm", "gt_h_norm",
                  "w_px_original", "h_px_original", "q_geo_original",
                  "q_min_original", "q_max_original", "q_geo_eff",
                  "q_min_eff", "q_max_eff", "rho_geo", "rho_min",
                  "matched_pred_conf", "matched_iou"):
            v = r.get(k)
            if isinstance(v, float):
                if np.isnan(v):
                    r[k] = ""
                else:
                    r[k] = round(v, 6)
        for k in ("matched_pred_x1", "matched_pred_y1", "matched_pred_x2", "matched_pred_y2"):
            v = r.get(k)
            if isinstance(v, float):
                r[k] = "" if np.isnan(v) else round(v, 3)

    out_path = Path(args.out)
    save_csv(all_rows, out_path, fieldnames=INSTANCE_FIELDS)

    elapsed = time.time() - t_start
    print("\n" + "=" * 78)
    print(f" instance_results.csv 已写出: {out_path}")
    print(f" 总行数: {len(all_rows)}")
    print(f" 期望行数 = GT总数 x 28 = ?  (见下)")
    print(f" 耗时: {elapsed/60:.1f} min")
    print("=" * 78)

    # 完整性自检
    from collections import Counter
    cnt = Counter(r["condition_id"] for r in all_rows)
    expected_conditions = {c[0] for c in list_conditions()}
    got_conditions = set(cnt.keys())
    missing_conditions = sorted(expected_conditions - got_conditions)

    # 每个条件下 GT 数应一致
    gt_per_cond = sorted(set(cnt.values()))
    complete = (len(missing_conditions) == 0) and (len(gt_per_cond) == 1)

    diag = {
        "weights": str(weights),
        "weights_sha256": h,
        "num_conditions_expected": len(list_conditions()),
        "num_conditions_present": len(got_conditions),
        "missing_conditions": missing_conditions,
        "gt_count_per_condition_unique": gt_per_cond,
        "total_rows": len(all_rows),
        "test_images": len(test_items),
        "blur_angle_deg": MOTION_BLUR_ANGLE_DEG,
        "clean_detected_missing": n_missing,
        "elapsed_min": round(elapsed / 60, 2),
        "condition_index": cond_index,
        "complete": complete,
        "dry_run": args.dry_run,
    }
    save_json(diag, RESULTS_DIR / ("experiment_run_diag_dryrun.json" if args.dry_run
                                   else "experiment_run_diag.json"))

    print(f"\n 条件完整性 : {'OK' if not missing_conditions else 'MISSING ' + str(missing_conditions)}")
    print(f" 每条件GT数 : {gt_per_cond}  {'(一致 OK)' if len(gt_per_cond)==1 else '(不一致 !!)'}")
    print(f" clean_detected 缺失: {n_missing}")
    print(f" complete   : {complete}")


if __name__ == "__main__":
    main()
