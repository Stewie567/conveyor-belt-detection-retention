# -*- coding: utf-8 -*-
"""
eval_lib.py — 固定 detector 的 Test 集推理 + 实例级匹配

被 02_clean_test_eval.py (clean baseline) 与
   04_run_controlled_inference.py (28 条件) 共用。

核心约束:
  - 权重固定 (last.pt), 全程不更新 (theta = constant)
  - conf >= 0.25, IoU >= 0.50, class-aware one-to-one
  - GT normalized 坐标不变
  - q 使用 effective sampling size: q_eff = alpha * q_original
"""
from __future__ import annotations

import gc
from pathlib import Path

import numpy as np

from common_exp import (CLASS_NAMES, CONF_THRESHOLD, DATASET_ROOT, IOU_MATCH_THRESHOLD,
                        MODELING_INCLUDE, PRIMARY_CLASSES, get_test_split,
                        load_split_per_image)
from degrade_lib import compute_rho, degrade_image
from match_lib import build_gt_records, match_detections, verify_one_to_one


def load_yolo(weights_path, device="0"):
    from ultralytics import YOLO
    model = YOLO(str(weights_path))
    return model


def run_inference(model, img_bgr, conf=CONF_THRESHOLD, device="0", imgsz=640):
    """
    对单张 BGR 图推理，返回 pred_list。
    pred_list 项: {"pred_idx", "class_id", "conf", "xyxy"}
    只保留 conf >= conf_thr 的预测。
    """
    results = model.predict(
        source=img_bgr,
        conf=conf,
        iou=0.7,          # NMS IoU (检测器内部 NMS, 与匹配 IoU 阈值无关)
        imgsz=imgsz,
        device=device,
        verbose=False,
        max_det=300,
        augment=False,    # 禁止 TTA
    )
    r = results[0]
    preds = []
    if r.boxes is not None and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        cf = r.boxes.conf.cpu().numpy()
        order = np.argsort(-cf)      # 按 conf 降序, 保证可复现
        for new_idx, i in enumerate(order):
            preds.append({
                "pred_idx": int(new_idx),
                "class_id": int(cls[i]),
                "conf": float(cf[i]),
                "xyxy": (float(xyxy[i][0]), float(xyxy[i][1]),
                         float(xyxy[i][2]), float(xyxy[i][3])),
            })
    del results
    return preds


def evaluate_one_image(model, img_path, label_path, alpha, blur_px, angle_deg,
                       condition_id, meta_row, split_info, device="0",
                       dry_run_degradation=False):
    """
    对单张图片 + 单个条件 执行完整评测。

    Returns
    -------
    (instance_rows, clean_flag_hint)
      instance_rows : 每个 GT 一行的记录 (detected / matched_* / rho_* / q_eff ...)
    """
    import cv2

    from common_exp import read_label_file

    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"无法读取图片: {img_path}")

    h0, w0 = img.shape[:2]

    # ---- 退化 (只作用于图像; GT 坐标不动) ----
    if dry_run_degradation:
        deg = degrade_image(img, alpha, blur_px, angle_deg, target_size=w0)
    else:
        deg = degrade_image(img, alpha, blur_px, angle_deg, target_size=w0)

    # ---- GT ----
    label_rows = read_label_file(label_path)
    gts = build_gt_records(label_rows, w0, h0)

    # ---- 推理 ----
    preds = run_inference(model, deg, conf=CONF_THRESHOLD, device=device, imgsz=w0)

    # ---- 匹配 ----
    matches, unmatched_gt, unmatched_pred = match_detections(
        gts, preds, iou_thr=IOU_MATCH_THRESHOLD)
    ok, msg = verify_one_to_one(matches)
    if not ok:
        raise RuntimeError(f"一对一约束被违反: {msg}")

    # 同类预测数 (用于诊断)
    same_cls_count = {}
    for p in preds:
        same_cls_count.setdefault(p["class_id"], 0)
        same_cls_count[p["class_id"]] += 1

    eff_size = int(round(w0 * alpha))

    rows = []
    for g in gts:
        gid = g["gt_id"]
        cid = g["class_id"]
        cname = CLASS_NAMES[cid]
        m = matches.get(gid)
        detected = 1 if m is not None else 0
        if m is not None:
            pid, iou_v, conf_v = m
            pbox = next(p["xyxy"] for p in preds if p["pred_idx"] == pid)
        else:
            iou_v = float("nan")
            conf_v = float("nan")
            pbox = (float("nan"),) * 4

        q_geo_o = g["q_geo"]
        q_min_o = g["q_min"]
        q_max_o = g["q_max"]

        q_geo_e = alpha * q_geo_o
        q_min_e = alpha * q_min_o
        q_max_e = alpha * q_max_o

        rows.append({
            "image_name": Path(img_path).name,
            "super_group_id": split_info.get("super_group_id", ""),
            "scene_group_id": split_info.get("scene_group_id", ""),
            "class_id": cid,
            "class_name": cname,
            "modeling_include": MODELING_INCLUDE[cname],
            "is_primary_class": cname in PRIMARY_CLASSES,

            "gt_id": gid,
            "gt_x_center": g["xc"],
            "gt_y_center": g["yc"],
            "gt_w_norm": g["w_norm"],
            "gt_h_norm": g["h_norm"],

            "w_px_original": g["w_px"],
            "h_px_original": g["h_px"],
            "q_geo_original": q_geo_o,
            "q_min_original": q_min_o,
            "q_max_original": q_max_o,

            "alpha": alpha,
            "effective_image_size": eff_size,
            "q_geo_eff": q_geo_e,
            "q_min_eff": q_min_e,
            "q_max_eff": q_max_e,

            "blur_px": blur_px,
            "blur_angle_deg": angle_deg,
            "rho_geo": compute_rho(blur_px, q_geo_e),
            "rho_min": compute_rho(blur_px, q_min_e),

            "condition_id": condition_id,

            "detected": detected,
            "matched_pred_conf": conf_v,
            "matched_iou": iou_v,
            "matched_pred_x1": pbox[0],
            "matched_pred_y1": pbox[1],
            "matched_pred_x2": pbox[2],
            "matched_pred_y2": pbox[3],
            "num_predictions_same_class": same_cls_count.get(cid, 0),
            "num_predictions_total": len(preds),

            # 稍后由调用方回填 (clean baseline 的 detected)
            "clean_detected": "",
            "analysis_subset_all_gt": 1,
        })

    del img, deg, preds, gts
    return rows


def iter_test_images():
    items = get_test_split()
    split_map = load_split_per_image()
    out = []
    for name, ip, lp in items:
        si = split_map.get(name, {})
        out.append((name, ip, lp, si))
    return out


if __name__ == "__main__":
    print("eval_lib 模块自检")
    print("  test images:", len(iter_test_images()))
    print("  conf_thr   :", CONF_THRESHOLD)
    print("  iou_thr    :", IOU_MATCH_THRESHOLD)
    print("  primary    :", PRIMARY_CLASSES)
