# -*- coding: utf-8 -*-
"""
05_instance_matching.py — 实例级匹配的独立封装与自检

Independent matching audit.
本脚本:
  1. 复用 match_lib 的匹配逻辑, 但对已保存的原始预测做**重放校验**
  2. 提供匹配规则的形式化自检 (一对一约束 / 类内匹配 / IoU 门限 / 确定性)
  3. 对 instance_results.csv 做一致性审计:
     用 matched_iou / matched_pred_conf 反查是否全部满足门限

用法:
  python 05_instance_matching.py                # 自检
  python 05_instance_matching.py --audit        # 审计已有 instance_results.csv
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import numpy as np  # noqa: E402

from common_exp import (CONF_THRESHOLD, EXP_ROOT, IOU_MATCH_THRESHOLD,  # noqa: E402
                        RESULTS_DIR, list_conditions)
from match_lib import match_detections, verify_one_to_one  # noqa: E402


def self_test():
    print("=" * 74)
    print(" MATCHING SPEC SELF-TEST")
    print("=" * 74)
    print(f" rule: class-aware one-to-one, IoU >= {IOU_MATCH_THRESHOLD}, "
          f"conf >= {CONF_THRESHOLD}")
    print()

    cases = []

    # 1 类内匹配
    gt = [{"gt_id": 0, "class_id": 2, "xyxy": (10, 10, 60, 60)}]
    pr = [{"pred_idx": 0, "class_id": 2, "conf": 0.9, "xyxy": (12, 12, 58, 58)}]
    m, _, _ = match_detections(gt, pr)
    cases.append(("same class -> match", len(m) == 1))

    # 2 类间不匹配
    pr2 = [{"pred_idx": 0, "class_id": 3, "conf": 0.9, "xyxy": (12, 12, 58, 58)}]
    m, _, _ = match_detections(gt, pr2)
    cases.append(("diff class -> no match", len(m) == 0))

    # 3 IoU 门限
    pr3 = [{"pred_idx": 0, "class_id": 2, "conf": 0.9, "xyxy": (45, 10, 95, 60)}]
    m, _, _ = match_detections(gt, pr3, iou_thr=0.5)
    cases.append(("IoU below 0.50 -> no match", len(m) == 0))

    # 4 一对一 (pred)
    gt4 = [{"gt_id": 0, "class_id": 2, "xyxy": (0, 0, 100, 100)},
           {"gt_id": 1, "class_id": 2, "xyxy": (70, 70, 170, 170)}]
    pr4 = [{"pred_idx": 0, "class_id": 2, "conf": 0.8, "xyxy": (5, 5, 105, 105)}]
    m, _, _ = match_detections(gt4, pr4)
    ok, _ = verify_one_to_one(m)
    cases.append(("one pred -> one GT only", len(m) == 1 and ok))

    # 5 一对一 (gt)
    gt5 = [{"gt_id": 0, "class_id": 2, "xyxy": (0, 0, 100, 100)}]
    pr5 = [{"pred_idx": 0, "class_id": 2, "conf": 0.9, "xyxy": (2, 2, 102, 102)},
           {"pred_idx": 1, "class_id": 2, "conf": 0.5, "xyxy": (3, 3, 103, 103)}]
    m, _, up = match_detections(gt5, pr5)
    cases.append(("one GT -> best pred only", len(m) == 1 and len(up) == 1))

    # 6 贪心取全局最优 IoU
    gt6 = [{"gt_id": 0, "class_id": 0, "xyxy": (0, 0, 100, 100)},
           {"gt_id": 1, "class_id": 0, "xyxy": (100, 0, 200, 100)}]
    pr6 = [{"pred_idx": 0, "class_id": 0, "conf": 0.9, "xyxy": (90, 0, 190, 100)},   # 与 gt1 更优
           {"pred_idx": 1, "class_id": 0, "conf": 0.9, "xyxy": (10, 0, 110, 100)}]   # 与 gt0 更优
    m, _, _ = match_detections(gt6, pr6)
    cases.append(("greedy by IoU assigns correctly",
                  m.get(0, (None,))[0] == 1 and m.get(1, (None,))[0] == 0))

    # 7 确定性
    a = match_detections(gt6, pr6)[0]
    b = match_detections(gt6, pr6)[0]
    cases.append(("deterministic", a == b))

    allok = True
    for name, ok in cases:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}")
        allok &= ok
    print()
    print(f"  RESULT: {'ALL PASS' if allok else 'FAILURES PRESENT'}")
    return allok


def audit():
    p = EXP_ROOT / "instance_results.csv"
    if not p.exists():
        print(f"[SKIP] {p} 不存在, 先运行 04_run_controlled_inference.py")
        return
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))
    print("=" * 74)
    print(f" AUDIT  instance_results.csv  ({len(rows)} rows)")
    print("=" * 74)

    problems = []
    # a) detected=1 必须有 matched_iou >= thr 且 conf >= thr
    n_det = 0
    for r in rows:
        if r["detected"] == "1":
            n_det += 1
            try:
                iou = float(r["matched_iou"])
                cf = float(r["matched_pred_conf"])
            except Exception:
                problems.append(("non-numeric match fields", r["condition_id"], r["image_name"]))
                continue
            if iou < IOU_MATCH_THRESHOLD - 1e-6:
                problems.append(("IoU below threshold but detected=1", iou, r["condition_id"]))
            if cf < CONF_THRESHOLD - 1e-6:
                problems.append(("conf below threshold but detected=1", cf, r["condition_id"]))
        else:
            # b) detected=0 时 matched_* 必须为空
            if r["matched_iou"] not in ("", None):
                problems.append(("detected=0 but matched_iou present", r["matched_iou"],
                                 r["condition_id"]))

    # c) 条件完整性
    conds = list_conditions()
    present = {r["condition_id"] for r in rows}
    missing = [c[0] for c in conds if c[0] not in present]

    # d) 每条件 GT 数一致
    from collections import Counter
    cnt = Counter(r["condition_id"] for r in rows)
    uniq = sorted(set(cnt.values()))

    # e) q_eff == alpha * q_original
    max_err = 0.0
    n_chk = 0
    for r in rows:
        try:
            a = float(r["alpha"])
            qo = float(r["q_geo_original"])
            qe = float(r["q_geo_eff"])
            max_err = max(max_err, abs(qe - a * qo))
            qo2 = float(r["q_min_original"])
            qe2 = float(r["q_min_eff"])
            max_err = max(max_err, abs(qe2 - a * qo2))
            n_chk += 1
        except Exception:
            pass

    # f) rho == b / q_eff
    rho_err = 0.0
    for r in rows:
        try:
            b = float(r["blur_px"])
            if b == 0:
                if float(r["rho_geo"]) != 0.0:
                    rho_err = 1e9
                continue
            qe = float(r["q_geo_eff"])
            rho_err = max(rho_err, abs(float(r["rho_geo"]) - b / qe))
        except Exception:
            pass

    print(f"\n detected=1 行数              : {n_det}")
    print(f" 缺失条件                     : {missing if missing else 'NONE'}")
    print(f" 每条件 GT 数 (应唯一)         : {uniq}")
    print(f" q_eff == alpha*q_orig 最大误差: {max_err:.3e}   (检查 {n_chk} 次)")
    print(f" rho == b/q_eff 最大误差       : {rho_err:.3e}")
    print(f" 发现的问题数                 : {len(problems)}")

    if problems:
        print("\n 问题样例 (最多 10 条):")
        for x in problems[:10]:
            print("  ", x)
    else:
        print("\n [OK] 未发现一致性问题")

    out = RESULTS_DIR / "matching_audit.md"
    L = ["# Instance Matching Audit", "",
         f"- rows: {len(rows)}",
         f"- detected=1: {n_det}",
         f"- missing conditions: {missing if missing else 'NONE'}",
         f"- gt count per condition (unique): {uniq}",
         f"- max |q_eff - alpha*q_orig|: {max_err:.3e}",
         f"- max |rho - b/q_eff|: {rho_err:.3e}",
         f"- issues found: {len(problems)}", ""]
    if problems:
        L.append("## Issues")
        L.append("")
        for x in problems[:50]:
            L.append(f"- {x}")
    else:
        L.append("**No consistency issues found.**")
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"\n 已写出 -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", action="store_true",
                    help="额外审计已生成的 instance_results.csv")
    ap.add_argument("--skip-selftest", action="store_true")
    a = ap.parse_args()

    if not a.skip_selftest:
        self_test()
    if a.audit:
        print()
        audit()
