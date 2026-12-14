# -*- coding: utf-8 -*-
"""
match_lib.py — class-aware one-to-one matching

Settings:
  - confidence >= 0.25
  - same class
  - IoU >= 0.50
  - one prediction -> at most one GT
  - one GT -> at most one prediction
  - 推荐 greedy by IoU (降序) 或 Hungarian

实现: 按 IoU 降序的贪心匹配 (稳定、可复现、无外部依赖)。
提供 verify_one_to_one() 用于自检约束是否被违反。
"""
from __future__ import annotations

import numpy as np

from common_exp import iou_xyxy


def match_detections(gt_list, pred_list, iou_thr=0.50):
    """
    Parameters
    ----------
    gt_list : list of dict
        每项: {"gt_id": int, "class_id": int, "xyxy": (x1,y1,x2,y2)}
    pred_list : list of dict
        每项: {"pred_idx": int, "class_id": int, "conf": float, "xyxy": (x1,y1,x2,y2)}
        (调用方已按 conf >= CONF_THRESHOLD 过滤, 并已做 class-agnostic NMS)
    iou_thr : float

    Returns
    -------
    matches : dict  gt_id -> (pred_idx, iou, conf)
    unmatched_gt : list of gt_id
    unmatched_pred : list of pred_idx
    """
    # 构造所有 (iou, gt_id, pred_idx) 候选, 仅同类且 IoU >= thr
    cands = []
    for g in gt_list:
        for p in pred_list:
            if g["class_id"] != p["class_id"]:
                continue
            iou = iou_xyxy(g["xyxy"], p["xyxy"])
            if iou >= iou_thr:
                cands.append((iou, g["gt_id"], p["pred_idx"], p["conf"]))

    # 按 IoU 降序; 相同 IoU 时用 (gt_id, pred_idx) 保证确定性
    cands.sort(key=lambda t: (-t[0], t[1], t[2]))

    used_gt = set()
    used_pred = set()
    matches = {}

    for iou, gid, pid, conf in cands:
        if gid in used_gt or pid in used_pred:
            continue
        used_gt.add(gid)
        used_pred.add(pid)
        matches[gid] = (pid, float(iou), float(conf))

    all_gt = {g["gt_id"] for g in gt_list}
    all_pred = {p["pred_idx"] for p in pred_list}
    unmatched_gt = sorted(all_gt - used_gt)
    unmatched_pred = sorted(all_pred - used_pred)

    return matches, unmatched_gt, unmatched_pred


def verify_one_to_one(matches) -> tuple:
    """验证一对一约束。返回 (ok, message)。"""
    gts = list(matches.keys())
    preds = [v[0] for v in matches.values()]
    if len(gts) != len(set(gts)):
        return False, "duplicate GT in matches"
    if len(preds) != len(set(preds)):
        return False, "duplicate prediction in matches (one pred matched to multiple GT)"
    return True, "ok"


def build_gt_records(label_rows, img_w, img_h):
    """
    把 YOLO 标签行转换为 GT 记录。

    Parameters
    ----------
    label_rows : [(cls_id, xc, yc, w, h), ...]  normalized
    img_w, img_h : int

    Returns
    -------
    list of dict, 每项包含 像素/归一化/尺度 信息
    """
    recs = []
    for i, (cid, xc, yc, w, h) in enumerate(label_rows):
        x1, y1, x2, y2 = (xc - w / 2) * img_w, (yc - h / 2) * img_h, \
                         (xc + w / 2) * img_w, (yc + h / 2) * img_h
        w_px = w * img_w
        h_px = h * img_h
        recs.append({
            "gt_id": i,
            "class_id": int(cid),
            "xc": float(xc), "yc": float(yc), "w_norm": float(w), "h_norm": float(h),
            "w_px": float(w_px), "h_px": float(h_px),
            "q_geo": float(np.sqrt(w_px * h_px)),
            "q_min": float(min(w_px, h_px)),
            "q_max": float(max(w_px, h_px)),
            "xyxy": (float(x1), float(y1), float(x2), float(y2)),
        })
    return recs


# ============================================================
# 自检
# ============================================================
def _self_test():
    print("=" * 70)
    print(" match_lib 自检")
    print("=" * 70)

    # 场景1: 简单 1-1 匹配
    gt = [{"gt_id": 0, "class_id": 0, "xyxy": (0, 0, 100, 100)}]
    pr = [{"pred_idx": 0, "class_id": 0, "conf": 0.9, "xyxy": (5, 5, 105, 105)}]
    m, ug, up = match_detections(gt, pr)
    print(f"  1-1 匹配: {m}  未匹配gt={ug} 未匹配pred={up}")
    assert len(m) == 1 and m[0][0] == 0

    # 场景2: 类别不同 -> 不匹配
    pr2 = [{"pred_idx": 0, "class_id": 1, "conf": 0.9, "xyxy": (5, 5, 105, 105)}]
    m2, _, _ = match_detections(gt, pr2)
    print(f"  类别不符: 匹配数={len(m2)}  (应为 0)")
    assert len(m2) == 0

    # 场景3: IoU 不足 -> 不匹配
    pr3 = [{"pred_idx": 0, "class_id": 0, "conf": 0.9, "xyxy": (200, 200, 300, 300)}]
    m3, _, _ = match_detections(gt, pr3)
    print(f"  IoU 不足: 匹配数={len(m3)}  (应为 0)")
    assert len(m3) == 0

    # 场景4: 一个 pred 对两个 GT -> 只能匹配 IoU 更高的那个
    gt4 = [{"gt_id": 0, "class_id": 0, "xyxy": (0, 0, 100, 100)},
           {"gt_id": 1, "class_id": 0, "xyxy": (60, 60, 160, 160)}]
    pr4 = [{"pred_idx": 0, "class_id": 0, "conf": 0.8, "xyxy": (0, 0, 110, 110)}]
    m4, ug4, up4 = match_detections(gt4, pr4)
    ok, msg = verify_one_to_one(m4)
    print(f"  1 pred vs 2 GT: 匹配={ {k: v[0] for k, v in m4.items()} } 未匹配gt={ug4}")
    print(f"    一对一约束: {ok} ({msg})")
    assert len(m4) == 1 and ok

    # 场景5: 两个 GT 竞争两个 pred -> 应得全局较优
    gt5 = [{"gt_id": 0, "class_id": 0, "xyxy": (0, 0, 100, 100)},
           {"gt_id": 1, "class_id": 0, "xyxy": (100, 100, 200, 200)}]
    pr5 = [{"pred_idx": 0, "class_id": 0, "conf": 0.7, "xyxy": (2, 2, 102, 102)},
           {"pred_idx": 1, "class_id": 0, "conf": 0.7, "xyxy": (98, 98, 198, 198)}]
    m5, _, _ = match_detections(gt5, pr5)
    ok5, msg5 = verify_one_to_one(m5)
    print(f"  2 GT vs 2 pred: 匹配={ {k: v[0] for k, v in m5.items()} } 一对一={ok5}")
    assert len(m5) == 2 and ok5

    # 场景6: 边界 IoU 阈值
    gt6 = [{"gt_id": 0, "class_id": 0, "xyxy": (0, 0, 100, 100)}]
    # IoU = 50/150 = 0.333 < 0.5
    pr6 = [{"pred_idx": 0, "class_id": 0, "conf": 0.9, "xyxy": (50, 0, 150, 100)}]
    from common_exp import iou_xyxy
    iou6 = iou_xyxy(gt6[0]["xyxy"], pr6[0]["xyxy"])
    m6, _, _ = match_detections(gt6, pr6, iou_thr=0.5)
    m6b, _, _ = match_detections(gt6, pr6, iou_thr=0.3)
    print(f"  IoU 边界: iou={iou6:.4f}  thr0.5->{len(m6)}匹配  thr0.3->{len(m6b)}匹配")
    assert len(m6) == 0 and len(m6b) == 1

    # 场景7: 确定性 (重复运行结果一致)
    import random as _r
    _r.seed(0)
    np.random.seed(0)
    gts = [{"gt_id": i, "class_id": i % 2, "xyxy": (i*30, 0, i*30+100, 100)} for i in range(6)]
    prs = [{"pred_idx": i, "class_id": i % 2, "conf": _r.random(), "xyxy": (i*30+3, 3, i*30+103, 103)} for i in range(6)]
    r1 = match_detections(gts, prs)[0]
    r2 = match_detections(gts, prs)[0]
    print(f"  确定性: 两次运行一致 = {r1 == r2}")
    assert r1 == r2

    print("\n 自检通过")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    _self_test()
