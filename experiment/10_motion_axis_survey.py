# -*- coding: utf-8 -*-
"""
10_motion_axis_survey.py — 全量绘制输送带走向 (方法学核验)

背景: 抽样发现 test 集存在不同机位, 皮带在画面中的走向可能不一致。
      运动模糊必须与皮带运动方向一致, 且全实验使用同一固定角度。
      因此在固定角度前, 必须对全部 222 张 test 图做走向测绘。

方法 (三重交叉验证):
  A. Gabor 滤波器组: 在多方向/多尺度上响应最强的方向 -> 纹理主方向
  B. 结构张量 (structure tensor): 梯度协方差矩阵的最小特征向量方向 -> 主导边缘走向
  C. 中位滤波后的 Hough 直线: 检测长直线段角度分布

输出:
  results/motion_axis_survey.csv       逐图结果
  visual_checks/motion_axis_survey.png 分布直方图 + 各类代表图
"""
from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common_exp import EXP_ROOT, RESULTS_DIR, VIS_DIR, ensure_dirs  # noqa: E402
from eval_lib import iter_test_images  # noqa: E402


def gabor_dominant_orientation(gray, angles=None):
    """
    在多个角度上做 Gabor 滤波, 返回响应最强的方向 (0-180, 纹理走向)。
    """
    if angles is None:
        angles = np.arange(0, 180, 5)
    g = gray.astype(np.float32) / 255.0
    scores = []
    for a in angles:
        resp = np.zeros_like(g)
        for lam in (8.0, 16.0):
            k = cv2.getGaborKernel((31, 31), 4.0, np.deg2rad(a), lam, 0.5, 0, ktype=cv2.CV_32F)
            k -= k.mean()
            r = cv2.filter2D(g, cv2.CV_32F, k)
            resp += np.abs(r)
        scores.append(resp.mean())
    scores = np.array(scores)
    return float(angles[int(np.argmax(scores))]), scores


def structure_tensor_orientation(gray):
    """
    结构张量: 主导边缘走向 = 最小特征值对应特征向量的方向。
    返回 (方向0-180, 各向异性 coherency)
    """
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
    # 平滑张量分量
    s = 5
    Jxx = cv2.GaussianBlur(gx * gx, (s, s), 0)
    Jyy = cv2.GaussianBlur(gy * gy, (s, s), 0)
    Jxy = cv2.GaussianBlur(gx * gy, (s, s), 0)
    # 逐像素解析
    tmp = np.sqrt((Jxx - Jyy) ** 2 + 4 * Jxy ** 2)
    l1 = 0.5 * (Jxx + Jyy + tmp)
    l2 = 0.5 * (Jxx + Jyy - tmp)
    coherency = ((l1 - l2) / (l1 + l2 + 1e-6))
    # 主导梯度方向 = 最大特征向量的方向
    theta = 0.5 * np.arctan2(2 * Jxy, (Jxx - Jyy))   # 梯度方向
    # 纹理走向 = 梯度方向 + 90
    orient = np.rad2deg(theta) + 90.0
    orient = np.mod(orient, 180.0)
    # 用 coherency 加权求主导方向 (圆统计, 双角)
    w = np.clip(coherency, 0, 1) ** 2
    ang2 = np.deg2rad(orient * 2)
    c = (w * np.cos(ang2)).sum()
    s_ = (w * np.sin(ang2)).sum()
    dom = np.rad2deg(np.arctan2(s_, c)) / 2.0
    dom = np.mod(dom, 180.0)
    return float(dom), float(coherency.mean())


def hough_lines_orientation(gray):
    """Hough 长直线角度分布 -> 最强峰角度。"""
    edges = cv2.Canny(gray, 50, 150)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                            minLineLength=120, maxLineGap=12)
    if lines is None:
        return float("nan"), 0
    angs = []
    for l in lines[:400]:
        x1, y1, x2, y2 = l[0]
        a = np.rad2deg(np.arctan2(y2 - y1, x2 - x1))
        a = np.mod(a, 180)
        angs.append(a)
    if not angs:
        return float("nan"), 0
    angs = np.array(angs)
    h, e = np.histogram(angs, bins=36, range=(0, 180))
    return float(e[int(np.argmax(h))] + 2.5), len(angs)


def main():
    ensure_dirs()
    items = iter_test_images()
    print(f"全量测绘 test 图: {len(items)} 张")

    rows = []
    for i, (name, ip, lp, si) in enumerate(items, 1):
        img = cv2.imread(str(ip), cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape
        roi = img[int(h * 0.12):int(h * 0.88), int(w * 0.12):int(w * 0.88)]
        roi = cv2.resize(roi, (256, 256), interpolation=cv2.INTER_AREA)
        roi = cv2.GaussianBlur(roi, (3, 3), 0)

        gab, _ = gabor_dominant_orientation(roi)
        st, coh = structure_tensor_orientation(roi)
        hg, nlines = hough_lines_orientation(roi)

        rows.append({
            "image_name": name,
            "super_group_id": si.get("super_group_id", ""),
            "scene_group_id": si.get("scene_group_id", ""),
            "gabor_deg": round(gab, 1),
            "structtensor_deg": round(st, 1),
            "hough_deg": "" if np.isnan(hg) else round(hg, 1),
            "structtensor_coherency": round(coh, 4),
            "hough_n_lines": nlines,
        })
        if i % 40 == 0:
            print(f"  ... {i}/{len(items)}")

    with open(RESULTS_DIR / "motion_axis_survey.csv", "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"\n已写出 -> {RESULTS_DIR/'motion_axis_survey.csv'}")

    # ---------------- 统计 ----------------
    gab = np.array([r["gabor_deg"] for r in rows])
    stt = np.array([r["structtensor_deg"] for r in rows])
    coh = np.array([r["structtensor_coherency"] for r in rows])

    def circ_stats(a_deg):
        """双角圆统计。"""
        a2 = np.deg2rad(np.asarray(a_deg) * 2)
        C, S = np.cos(a2).mean(), np.sin(a2).mean()
        R = np.hypot(C, S)
        mu = np.rad2deg(np.arctan2(S, C)) / 2.0
        return float(np.mod(mu, 180.0)), float(R)

    for lab, arr in [("Gabor", gab), ("StructTensor", stt)]:
        mu, R = circ_stats(arr)
        # 与 90° 的角距
        d = np.abs(((arr - 90) + 90) % 180 - 90)
        print(f"\n[{lab}]")
        print(f"  圆统计均值方向 : {mu:.1f} deg   (concentration R={R:.3f})")
        print(f"  中位数         : {np.median(arr):.1f} deg")
        print(f"  相对 90deg 角距: 中位 {np.median(d):.1f}  均值 {d.mean():.1f}  最大 {d.max():.1f}")
        for thr in (10, 20, 30):
            print(f"    角距 <= {thr}deg 的比例: {(d <= thr).mean()*100:.1f}%")

    # 分桶
    bins = [0, 30, 60, 75, 90, 105, 120, 150, 180]
    hg_, _ = np.histogram(gab, bins=bins)
    hs_, _ = np.histogram(stt, bins=bins)
    print(f"\n方向分布 (bins {bins})")
    print(f"  Gabor       : {list(hg_)}")
    print(f"  StructTensor: {list(hs_)}")

    # 按 super_group 看
    print("\n按 super_group 分组的方向中位数:")
    by_sg = defaultdict(list)
    for r in rows:
        by_sg[r["super_group_id"]].append((r["gabor_deg"], r["structtensor_deg"]))
    for sg, v in sorted(by_sg.items()):
        g = np.array([x[0] for x in v])
        s = np.array([x[1] for x in v])
        print(f"  {sg:22s} n={len(v):4d}  gabor_med={np.median(g):6.1f}  st_med={np.median(s):6.1f}")

    # ---------------- 可视化 ----------------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(1, 3, figsize=(19, 5))

    ax = axes[0]
    ax.hist(gab, bins=np.arange(0, 181, 5), color="#1f77b4", alpha=0.75, label="Gabor")
    ax.hist(stt, bins=np.arange(0, 181, 5), color="#ff7f0e", alpha=0.55, label="Structure Tensor")
    ax.axvline(90, color="red", ls="--", lw=2, label="candidate 90 deg")
    ax.set_xlabel("belt texture orientation (deg)  0=horizontal, 90=vertical")
    ax.set_ylabel("image count")
    ax.set_title("Belt orientation distribution (all 222 test images)")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    d90 = np.abs(((gab - 90) + 90) % 180 - 90)
    ax.hist(d90, bins=np.arange(0, 91, 5), color="#2ca02c", alpha=0.8)
    ax.axvline(np.median(d90), color="red", ls="--", lw=2,
               label=f"median = {np.median(d90):.1f} deg")
    ax.set_xlabel("angular distance from 90 deg (vertical)")
    ax.set_ylabel("image count")
    ax.set_title("Deviation from 90 deg (Gabor)")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[2]
    ax.scatter(gab, stt, s=14, alpha=0.5, c=coh, cmap="viridis")
    ax.plot([0, 180], [0, 180], "r--", lw=1.5, label="y=x (perfect agreement)")
    ax.axhline(90, color="gray", ls=":", lw=1)
    ax.axvline(90, color="gray", ls=":", lw=1)
    ax.set_xlabel("Gabor orientation (deg)")
    ax.set_ylabel("Structure-tensor orientation (deg)")
    ax.set_title("Method agreement (color = coherency)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    fig.suptitle("Motion-axis survey: all 222 test images  (belt longitudinal orientation)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(VIS_DIR / "motion_axis_survey.png", dpi=110, bbox_inches="tight")
    plt.close()
    print(f"\n已写出 -> {VIS_DIR/'motion_axis_survey.png'}")


if __name__ == "__main__":
    main()
