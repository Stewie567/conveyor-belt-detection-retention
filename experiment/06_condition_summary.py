# -*- coding: utf-8 -*-
"""
06_condition_summary.py — 每个 degradation condition 的汇总

Settings:
  - 每个条件: num_gt, TP, FN, FP, Recall, Precision, F1
  - 分类别 recall: foreign / block / hole / crack
  - primary_classes_recall (foreign+hole+crack, 不含 block)
  - 必须记录 num_super_groups_with_class
    (hole_num_super_groups / crack_num_super_groups, 避免把同场景多实例当独立场景)

输入: instance_results.csv
输出: condition_results.csv
      condition_summaries/condition_detail_<cid>.csv  (每条件逐实例)
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from common_exp import (CLASS_NAMES, COND_DIR, EXP_ROOT, MODELING_INCLUDE,  # noqa: E402
                        PRIMARY_CLASSES, RESULTS_DIR, list_conditions, save_csv)

INSTANCE_CSV = EXP_ROOT / "instance_results.csv"
COND_CSV = EXP_ROOT / "condition_results.csv"


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return p, r, f1


def load_rows(path):
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def main():
    if not INSTANCE_CSV.exists():
        print(f"[FATAL] 未找到 {INSTANCE_CSV}")
        print("请先运行 04_run_controlled_inference.py")
        sys.exit(2)

    rows = load_rows(INSTANCE_CSV)
    print(f"读取 instance_results.csv: {len(rows)} 行")

    # 预计算: 每个 (condition, image, class) 的预测总数, 用于算 FP
    # 每张图每类的预测数在行里是重复的, 需要去重
    cond_img_cls_pred = {}
    seen = set()
    for r in rows:
        k = (r["condition_id"], r["image_name"], r["class_name"])
        if k in seen:
            continue
        seen.add(k)
        cond_img_cls_pred[k] = int(float(r["num_predictions_same_class"] or 0))

    # 每个 GT 实例总数 (用于总样本量)
    cond_stats = defaultdict(lambda: {
        "n_gt": 0, "n_detected": 0,
        "cls": defaultdict(lambda: {"gt": 0, "det": 0}),
        "sg": defaultdict(set),          # class -> set(super_group_id)
        "all_sg": set(),
    })
    # 每条件每类的预测总数
    cond_cls_pred = defaultdict(lambda: defaultdict(int))
    for (cid, im, cn), v in cond_img_cls_pred.items():
        cond_cls_pred[cid][cn] += v
    # 每条件每类的 TP
    cond_cls_tp = defaultdict(lambda: defaultdict(int))

    for r in rows:
        cid = r["condition_id"]
        st = cond_stats[cid]
        cn = r["class_name"]
        det = int(float(r["detected"]))
        st["n_gt"] += 1
        st["n_detected"] += det
        st["cls"][cn]["gt"] += 1
        st["cls"][cn]["det"] += det
        if r["super_group_id"]:
            st["sg"][cn].add(r["super_group_id"])
            st["all_sg"].add(r["super_group_id"])
        if det:
            cond_cls_tp[cid][cn] += 1

    # 每个条件每图每类的 GT 数 (用于 FN 视角/总数核对)
    out_rows = []
    for cid, alpha, b in list_conditions():
        if cid not in cond_stats:
            # 缺失条件: 也要输出一行, 标注缺失
            out_rows.append({
                "condition_id": cid, "alpha": alpha, "blur_px": b,
                "num_gt": 0, "TP": 0, "FN": 0, "FP": 0,
                "Recall": "", "Precision": "", "F1": "",
                "foreign_recall": "", "block_recall": "", "hole_recall": "", "crack_recall": "",
                "primary_classes_recall": "",
                "foreign_num_super_groups": "", "block_num_super_groups": "",
                "hole_num_super_groups": "", "crack_num_super_groups": "",
                "num_super_groups_total": "",
                "num_images": "", "MISSING": "YES",
            })
            continue

        st = cond_stats[cid]
        tp_total = 0
        fp_total = 0
        fn_total = 0
        row = {
            "condition_id": cid,
            "alpha": alpha,
            "blur_px": b,
            "num_gt": st["n_gt"],
        }
        # 分类别
        cell = {}
        for c in ["foreign", "block", "hole", "crack"]:
            gt_c = st["cls"][c]["gt"]
            det_c = st["cls"][c]["det"]
            pred_c = cond_cls_pred[cid].get(c, 0)
            tp_c = cond_cls_tp[cid].get(c, 0)
            fp_c = max(0, pred_c - tp_c)
            fn_c = gt_c - det_c
            tp_total += tp_c
            fp_total += fp_c
            fn_total += fn_c
            cell[c] = {
                "gt": gt_c, "tp": tp_c, "fp": fp_c, "fn": fn_c,
                "recall": (det_c / gt_c) if gt_c > 0 else None,
                "n_sg": len(st["sg"].get(c, set())),
            }

        R_tot = st["n_detected"] / st["n_gt"] if st["n_gt"] > 0 else None
        P_tot = tp_total / (tp_total + fp_total) if (tp_total + fp_total) > 0 else None
        F_tot = (2 * P_tot * R_tot / (P_tot + R_tot)) if (P_tot and R_tot and (P_tot + R_tot) > 0) else None

        p_gt = sum(cell[c]["gt"] for c in PRIMARY_CLASSES)
        p_det = sum(cell[c]["tp"] for c in PRIMARY_CLASSES) + sum(
            (st["cls"][c]["det"] - cell[c]["tp"]) for c in PRIMARY_CLASSES)  # = sum det
        p_det = sum(st["cls"][c]["det"] for c in PRIMARY_CLASSES)
        p_rec = (p_det / p_gt) if p_gt > 0 else None

        row.update({
            "TP": tp_total,
            "FN": fn_total,
            "FP": fp_total,
            "Recall": None if R_tot is None else round(R_tot, 6),
            "Precision": None if P_tot is None else round(P_tot, 6),
            "F1": None if F_tot is None else round(F_tot, 6),
            "foreign_recall": None if cell["foreign"]["recall"] is None else round(cell["foreign"]["recall"], 6),
            "block_recall": None if cell["block"]["recall"] is None else round(cell["block"]["recall"], 6),
            "hole_recall": None if cell["hole"]["recall"] is None else round(cell["hole"]["recall"], 6),
            "crack_recall": None if cell["crack"]["recall"] is None else round(cell["crack"]["recall"], 6),
            "primary_classes_recall": None if p_rec is None else round(p_rec, 6),

            # : 独立物理场景数
            "foreign_num_super_groups": cell["foreign"]["n_sg"],
            "block_num_super_groups": cell["block"]["n_sg"],
            "hole_num_super_groups": cell["hole"]["n_sg"],
            "crack_num_super_groups": cell["crack"]["n_sg"],
            "num_super_groups_total": len(st["all_sg"]),
            "num_images": len({r["image_name"] for r in rows if r["condition_id"] == cid}),
            "MISSING": "NO",
        })
        out_rows.append(row)

    # 数值 None -> "" ; 布尔 -> 字符串
    for r in out_rows:
        for k, v in list(r.items()):
            if v is None:
                r[k] = ""

    fields = ["condition_id", "alpha", "blur_px",
              "num_gt", "TP", "FN", "FP", "Recall", "Precision", "F1",
              "foreign_recall", "block_recall", "hole_recall", "crack_recall",
              "primary_classes_recall",
              "foreign_num_super_groups", "block_num_super_groups",
              "hole_num_super_groups", "crack_num_super_groups",
              "num_super_groups_total", "num_images", "MISSING"]
    save_csv(out_rows, COND_CSV, fieldnames=fields)
    print(f"\n已写出: {COND_CSV}  ({len(out_rows)} 行)")

    # ---- 控制台概览 ----
    print("\n" + "=" * 118)
    print(" CONDITION RESULTS OVERVIEW")
    print("=" * 118)
    hdr = (f" {'condition':10s} {'a':>5s} {'b':>3s} {'GT':>5s} {'TP':>5s} {'FN':>5s} {'FP':>5s} "
           f"{'Recall':>7s} {'Prec':>7s} {'F1':>7s} | "
           f"{'fore':>6s} {'blok':>6s} {'hole':>6s} {'crac':>6s} {'PRIM':>6s} | "
           f"{'nSG_f':>5s} {'nSG_h':>5s} {'nSG_c':>5s}")
    print(hdr)
    print("-" * 118)
    for r in out_rows:
        def g(k):
            v = r.get(k, "")
            return str(v) if v != "" else "-"

        def f6(k):
            v = r.get(k, "")
            try:
                return f"{float(v):6.3f}"
            except Exception:
                return "     -"

        a_s = str(r["alpha"])
        b_s = str(r["blur_px"])
        print(f" {r['condition_id']:10s} {a_s:>5s} {b_s:>3s} "
              f"{r['num_gt']:>5} {r['TP']:>5} {r['FN']:>5} {r['FP']:>5} "
              f"{f6('Recall'):>7s} {f6('Precision'):>7s} {f6('F1'):>7s} | "
              f"{f6('foreign_recall')} {f6('block_recall')} {f6('hole_recall')} "
              f"{f6('crack_recall')} {f6('primary_classes_recall')} | "
              f"{g('foreign_num_super_groups'):>5s} {g('hole_num_super_groups'):>5s} "
              f"{g('crack_num_super_groups'):>5s}")

    # ---- 保存各条件明细 ----
    by_cond = defaultdict(list)
    for r in rows:
        by_cond[r["condition_id"]].append(r)
    for cid, rs in by_cond.items():
        save_csv(rs, COND_DIR / f"condition_detail_{cid}.csv")
    print(f"\n已写出 {len(by_cond)} 个条件明细到 {COND_DIR}")


if __name__ == "__main__":
    main()
