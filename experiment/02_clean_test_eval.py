# -*- coding: utf-8 -*-
"""
02_clean_test_eval.py — Clean Test baseline (alpha=1.0, b=0)

Settings:
  - 只在 Test (222 张) 上做 clean inference
  - conf = 0.25, IoU match = 0.50 (固定, 不用 Test 调参)
  - class-aware one-to-one matching
  - 保存 TP / FN / FP / Recall / Precision / F1, 以及 per-class Recall
  - 不只看 mAP, 核心是实例级 detected / missed

额外: 生成 clean_test_predictions.csv (逐实例) 供 04 脚本回填 clean_detected 校验。

用法:
  python 02_clean_test_eval.py --weights ../baseline_model/last.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common_exp import (CLASS_NAMES, CONF_THRESHOLD, EXP_ROOT, IOU_MATCH_THRESHOLD,  # noqa: E402
                        MODELING_INCLUDE, PRIMARY_CLASSES, RESULTS_DIR,
                        ensure_dirs, save_csv, save_json, set_seed)
from eval_lib import evaluate_one_image, iter_test_images, load_yolo  # noqa: E402


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(EXP_ROOT / "baseline_model" / "last.pt"))
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    ensure_dirs()
    set_seed()

    wpath = Path(args.weights)
    if not wpath.exists():
        print(f"[FATAL] 权重不存在: {wpath}")
        sys.exit(2)

    print("=" * 78)
    print(" CLEAN TEST BASELINE  (alpha=1.00, blur_px=0)")
    print("=" * 78)
    print(f" weights  : {wpath}")
    print(f" conf_thr : {CONF_THRESHOLD}")
    print(f" iou_thr  : {IOU_MATCH_THRESHOLD}")
    print(f" thresh tuned on test: False")
    print("=" * 78)

    model = load_yolo(wpath, device=args.device)
    items = iter_test_images()
    print(f" test images: {len(items)}")

    rows = []
    t0 = time.time()
    for i, (name, ip, lp, si) in enumerate(items, 1):
        r = evaluate_one_image(
            model=model, img_path=ip, label_path=lp,
            alpha=1.0, blur_px=0, angle_deg=90.0,
            condition_id="a100_b00", meta_row=None, split_info=si,
            device=args.device,
        )
        rows.extend(r)
        if i % 50 == 0:
            print(f"  ... {i}/{len(items)}")

    print(f" 完成, 耗时 {time.time()-t0:.1f}s, 实例数 {len(rows)}")

    # ---------------- 汇总 ----------------
    per_class = defaultdict(lambda: {"tp": 0, "fn": 0, "fp": 0})
    total_tp = total_fn = 0
    total_fp = 0

    for r in rows:
        c = r["class_name"]
        if r["detected"] == 1:
            per_class[c]["tp"] += 1
            total_tp += 1
        else:
            per_class[c]["fn"] += 1
            total_fn += 1
        # FP: 该类预测数 - 该类 TP
        fp_c = max(0, r["num_predictions_same_class"] - 1) if r["detected"] == 1 \
            else r["num_predictions_same_class"]
        # 注意: 这是 per-GT 视角的稳健近似; 全局 FP 用聚合方式重算于下方
    # 全局 FP 的正确算法: 遍历每张图, FP = 未匹配预测数
    # 这里用另一种等价途径: 重新推理一次不便, 故从 rows 里拿到每图预测总数
    # -> 在 05/06 脚本中用完整 per-image 信息重算; 此处给出基于 GT 视角的 FP 近似

    # 更准确的 FP: 用 per-image 聚合
    img_pred_total = {}
    img_cls_pred = {}
    for r in rows:
        img_pred_total[r["image_name"]] = r["num_predictions_total"]
        img_cls_pred[(r["image_name"], r["class_name"])] = r["num_predictions_same_class"]
    # 每图每类的匹配数
    img_cls_tp = defaultdict(int)
    for r in rows:
        if r["detected"] == 1:
            img_cls_tp[(r["image_name"], r["class_name"])] += 1
    # 该类预测总数
    cls_pred_total = defaultdict(int)
    seen_img_cls = set()
    for (im, cn), v in img_cls_pred.items():
        if (im, cn) in seen_img_cls:
            continue
        seen_img_cls.add((im, cn))
        cls_pred_total[cn] += v
    cls_tp_total = defaultdict(int)
    for r in rows:
        if r["detected"] == 1:
            cls_tp_total[r["class_name"]] += 1

    for c in CLASS_NAMES.values():
        tp = cls_tp_total.get(c, 0)
        pred_tot = cls_pred_total.get(c, 0)
        fp = max(0, pred_tot - tp)
        fn = per_class[c]["fn"]
        per_class[c] = {"tp": tp, "fp": fp, "fn": fn}

    total_tp = sum(v["tp"] for v in per_class.values())
    total_fp = sum(v["fp"] for v in per_class.values())
    total_fn = sum(v["fn"] for v in per_class.values())

    P, R, F1 = prf(total_tp, total_fp, total_fn)

    # primary classes (foreign / hole / crack)
    p_tp = sum(per_class[c]["tp"] for c in PRIMARY_CLASSES)
    p_fp = sum(per_class[c]["fp"] for c in PRIMARY_CLASSES)
    p_fn = sum(per_class[c]["fn"] for c in PRIMARY_CLASSES)
    pP, pR, pF1 = prf(p_tp, p_fp, p_fn)

    print("\n" + "=" * 78)
    print(" CLEAN TEST RESULT")
    print("=" * 78)
    print(f" {'class':10s} {'GT':>6s} {'TP':>6s} {'FN':>6s} {'FP':>6s} "
          f"{'Prec':>8s} {'Recall':>8s} {'F1':>8s}  modeling_include")
    for c in ["foreign", "block", "hole", "crack"]:
        v = per_class[c]
        n_gt = v["tp"] + v["fn"]
        p_, r_, f_ = prf(v["tp"], v["fp"], v["fn"])
        print(f" {c:10s} {n_gt:6d} {v['tp']:6d} {v['fn']:6d} {v['fp']:6d} "
              f"{p_:8.4f} {r_:8.4f} {f_:8.4f}  {MODELING_INCLUDE[c]}")
    print("-" * 78)
    print(f" {'ALL':10s} {total_tp+total_fn:6d} {total_tp:6d} {total_fn:6d} {total_fp:6d} "
          f"{P:8.4f} {R:8.4f} {F1:8.4f}")
    print(f" {'PRIMARY':10s} {p_tp+p_fn:6d} {p_tp:6d} {p_fn:6d} {p_fp:6d} "
          f"{pP:8.4f} {pR:8.4f} {pF1:8.4f}   (foreign+hole+crack)")
    print("=" * 78)

    # ---- 保存逐实例 ----
    inst_rows = []
    for r in rows:
        inst_rows.append({
            "image_name": r["image_name"],
            "super_group_id": r["super_group_id"],
            "scene_group_id": r["scene_group_id"],
            "class_id": r["class_id"],
            "class_name": r["class_name"],
            "modeling_include": r["modeling_include"],
            "gt_id": r["gt_id"],
            "w_px_original": round(r["w_px_original"], 4),
            "h_px_original": round(r["h_px_original"], 4),
            "q_geo_original": round(r["q_geo_original"], 4),
            "q_min_original": round(r["q_min_original"], 4),
            "q_max_original": round(r["q_max_original"], 4),
            "detected": r["detected"],
            "matched_pred_conf": round(r["matched_pred_conf"], 6) if isinstance(r["matched_pred_conf"], float) else "",
            "matched_iou": round(r["matched_iou"], 6) if isinstance(r["matched_iou"], float) else "",
            "num_predictions_same_class": r["num_predictions_same_class"],
            "num_predictions_total": r["num_predictions_total"],
        })
    save_csv(inst_rows, RESULTS_DIR / "clean_test_predictions.csv")

    # ---- 保存 metrics json ----
    metrics = {
        "condition": {"alpha": 1.0, "blur_px": 0, "condition_id": "a100_b00"},
        "weights": str(wpath),
        "confidence_threshold": CONF_THRESHOLD,
        "iou_matching_threshold": IOU_MATCH_THRESHOLD,
        "thresholds_tuned_on_test": False,
        "strategy": "class-aware one-to-one greedy matching by IoU (descending)",
        "num_test_images": len(items),
        "num_gt_instances": total_tp + total_fn,
        "overall": {
            "TP": total_tp, "FN": total_fn, "FP": total_fp,
            "Recall": round(R, 6), "Precision": round(P, 6), "F1": round(F1, 6),
        },
        "primary_classes": {
            "classes": list(PRIMARY_CLASSES),
            "TP": p_tp, "FN": p_fn, "FP": p_fp,
            "Recall": round(pR, 6), "Precision": round(pP, 6), "F1": round(pF1, 6),
        },
        "per_class": {},
    }
    for c in ["foreign", "block", "hole", "crack"]:
        v = per_class[c]
        pp, rr, ff = prf(v["tp"], v["fp"], v["fn"])
        metrics["per_class"][c] = {
            "num_gt": v["tp"] + v["fn"],
            "TP": v["tp"], "FN": v["fn"], "FP": v["fp"],
            "Recall": round(rr, 6), "Precision": round(pp, 6), "F1": round(ff, 6),
            "modeling_include": MODELING_INCLUDE[c],
        }
    save_json(metrics, EXP_ROOT / "clean_test_metrics.json")
    print(f"\n 已写出: {EXP_ROOT/'clean_test_metrics.json'}")
    print(f" 已写出: {RESULTS_DIR/'clean_test_predictions.csv'}")


if __name__ == "__main__":
    main()
