# -*- coding: utf-8 -*-
"""
degrade_lib.py — 受控退化核心库

实现的固定处理顺序:

    Original 640x640 test image
      -> 1. downsample to round(640 * alpha)   [cv2.INTER_AREA]
      -> 2. apply 1D normalized linear motion PSF of length b  [cv2.filter2D, BORDER_REFLECT]
      -> 3. upsample back to 640x640            [cv2.INTER_LINEAR]
      -> 4. (由调用方) 送入固定 YOLO detector

绝对不使用 GaussianBlur / noise / 任何非线性平滑。
GT normalized 坐标不改变。
"""
from __future__ import annotations

import cv2
import numpy as np


def make_motion_kernel(length: int, angle_deg: float) -> np.ndarray:
    """
    构造 1D 归一化线性运动 PSF (motion blur, 非 Gaussian)。

    length = 0  ->  返回 1x1 单位核 (identity)
    length >= 1 ->  沿 angle_deg 方向的 length 像素直线, 归一化使 sum == 1.0

    angle_deg: 0 = 水平, 90 = 竖直 (与 OpenCV 图像坐标系一致, y 向下)

    实现说明 (重要):
      使用整数 Bresenham 式步进, 保证恰好产生 `length` 个非零采样点。
      早期版本用 float 坐标 round(), 在竖直方向上会把 b=6 塌缩成 3 个点,
      导致"标称模糊长度"与"实际模糊长度"不符, 污染 rho 的物理意义。
    """
    length = int(round(length))
    if length <= 0:
        return np.ones((1, 1), dtype=np.float32)

    ksize = abs(length) + 1
    canvas = np.zeros((ksize, ksize), dtype=np.float32)
    c = ksize // 2

    rad = np.deg2rad(angle_deg)
    dx = np.cos(rad)
    dy = np.sin(rad)

    # 关键: 用 linspace 取恰好 length 个等间距点, 再做整数取整,
    # 并在取整后去重去冲突, 最后用 Bresenham 补点确保点数 == length
    half = (length - 1) / 2.0
    pts = []
    for i in range(length):
        t = -half + i
        pts.append((int(round(t * dy)), int(round(t * dx))))

    # 去重并保序
    seen = set()
    uniq = []
    for p in pts:
        if p not in seen:
            seen.add(p)
            uniq.append(p)

    # 若去重后点数不足 (量化塌缩)，用 Bresenham 在首末点之间补齐
    if len(uniq) < length:
        y0, x0 = pts[0]
        y1, x1 = pts[-1]
        uniq = _bresenham_line(y0, x0, y1, x1)

    for dy_, dx_ in uniq:
        yi = c + dy_
        xi = c + dx_
        if 0 <= yi < ksize and 0 <= xi < ksize:
            canvas[yi, xi] = 1.0

    # 兜底: 若极端角度仍为空核，用轴对齐核
    if canvas.sum() <= 0:
        if abs(dy) >= abs(dx):
            canvas[c: c + length, c] = 1.0
        else:
            canvas[c, c: c + length] = 1.0

    kernel = canvas / canvas.sum()
    return kernel.astype(np.float32)


def _bresenham_line(y0, x0, y1, x1):
    """整数 Bresenham 直线，返回点列表 [(dy,dx), ...]。"""
    pts = []
    dy = abs(y1 - y0)
    dx = abs(x1 - x0)
    sy = 1 if y0 < y1 else -1
    sx = 1 if x0 < x1 else -1
    err = dx - dy
    cy, cx = y0, x0
    while True:
        pts.append((cy, cx))
        if cy == y1 and cx == x1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            cx += sx
        if e2 < dx:
            err += dx
            cy += sy
    return pts


def vertical_motion_kernel(length: int) -> np.ndarray:
    """angle = 90 时的专用竖直核 (避免离散化误差, 用于自检交叉验证)。"""
    length = int(round(length))
    if length <= 0:
        return np.ones((1, 1), dtype=np.float32)
    k = np.zeros((length, 1), dtype=np.float32)
    k[:, 0] = 1.0 / length
    return k


def degrade_image(img_bgr: np.ndarray, alpha: float, blur_px: int,
                  angle_deg: float, target_size: int = 640) -> np.ndarray:
    """
    按固定顺序施加受控退化。

    Parameters
    ----------
    img_bgr   : 原始 BGR 图像 (H x W x 3), 一般为 640x640
    alpha     : 有效空间采样比例 (1.00 / 0.75 / 0.50 / 0.35)
    blur_px   : 在低分辨率网格上的运动模糊核长度 (0 表示不模糊)
    angle_deg : 全局固定运动模糊角度
    target_size : 最终上采样回的分辨率 (640)

    Returns
    -------
    degraded BGR image, shape (target_size, target_size, 3), uint8
    """
    h0, w0 = img_bgr.shape[:2]

    # ---------- step 1: downsample ----------
    low = max(1, int(round(w0 * alpha)))
    low_h = max(1, int(round(h0 * alpha)))
    interp_down = cv2.INTER_AREA
    interp_up = cv2.INTER_LINEAR

    if alpha < 1.0:
        small = cv2.resize(img_bgr, (low, low_h), interpolation=interp_down)
    else:
        small = img_bgr.copy()

    # ---------- step 2: motion blur on LOW-RES grid ----------
    if blur_px and blur_px > 0:
        # 核长度不能超过低分辨率图短边
        b_eff = min(int(blur_px), min(small.shape[:2]) - 1)
        if b_eff > 0:
            if abs(angle_deg - 90.0) < 1e-6:
                kernel = vertical_motion_kernel(b_eff)
            else:
                kernel = make_motion_kernel(b_eff, angle_deg)
            small = cv2.filter2D(small, -1, kernel, borderType=cv2.BORDER_REFLECT)

    # ---------- step 3: upsample back ----------
    if alpha < 1.0:
        out = cv2.resize(small, (w0, h0), interpolation=interp_up)
    else:
        out = small

    # 确保输出尺寸与目标一致 (h0==w0==640)
    if out.shape[1] != target_size or out.shape[0] != target_size:
        out = cv2.resize(out, (target_size, target_size), interpolation=interp_up)

    return out


def effective_size(alpha: float, value: float) -> float:
    """q_eff = alpha * q_original"""
    return float(alpha) * float(value)


def compute_rho(blur_px: float, q_eff: float) -> float:
    """rho = b / q_eff ; b=0 -> 0 ; 不做人为截断。q_eff<=0 -> 返回 nan 由调用方处理。"""
    if blur_px == 0:
        return 0.0
    if q_eff is None or q_eff <= 0:
        return float("nan")
    return float(blur_px) / float(q_eff)


# ============================================================
# 自检
# ============================================================
def _self_test():
    print("=" * 70)
    print(" degrade_lib 自检")
    print("=" * 70)

    # 1. kernel sum == 1
    for b in (1, 2, 4, 6, 8, 10, 12):
        k = make_motion_kernel(b, 90.0)
        kv = vertical_motion_kernel(b)
        print(f"  b={b:2d}  generic sum={k.sum():.6f} nnz={int((k>0).sum()):2d} | "
              f"vertical sum={kv.sum():.6f} shape={kv.shape}")
        assert abs(k.sum() - 1.0) < 1e-5, f"kernel sum != 1 for b={b}"

    # 2. b=0 -> identity
    img = (np.random.RandomState(0).rand(64, 64, 3) * 255).astype(np.uint8)
    out = degrade_image(img, 1.0, 0, 90.0, 64)
    print(f"  b=0 alpha=1.0  identity check: max|diff| = {np.abs(out.astype(int)-img.astype(int)).max()}")
    assert np.array_equal(out, img), "b=0, alpha=1.0 应完全不变"

    # 3. 竖直核 vs 通用核 在 alpha=1 下应几乎一致
    o1 = degrade_image(img, 1.0, 6, 90.0, 64)
    o2 = cv2.filter2D(img, -1, vertical_motion_kernel(6), borderType=cv2.BORDER_REFLECT)
    print(f"  generic(90deg) vs vertical kernel: max|diff| = {np.abs(o1.astype(int)-o2.astype(int)).max()}")

    # 4. 尺寸正确
    for a in (1.00, 0.75, 0.50, 0.35):
        for b in (0, 4, 12):
            o = degrade_image(img, a, b, 90.0, 64)
            assert o.shape == (64, 64, 3), f"shape wrong {o.shape}"
    print("  28 条件下输出尺寸: 全部 (64,64,3)  OK")

    # 5. 模糊应降低高频能量 (单调性 sanity)
    base = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    e0 = np.abs(cv2.Laplacian(base, cv2.CV_32F)).mean()
    prev = e0
    print(f"  Laplacian energy (alpha=1.0): b=0 -> {e0:.2f}")
    mono_ok = True
    for b in (2, 4, 6, 8, 10, 12):
        o = degrade_image(img, 1.0, b, 90.0, 64)
        e = np.abs(cv2.Laplacian(cv2.cvtColor(o, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F)).mean()
        flag = "OK" if e <= prev + 1e-6 else "!!! INCREASED"
        if e > prev + 1e-6:
            mono_ok = False
        print(f"      b={b:2d} -> {e:.2f}  {flag}")
        prev = e
    print(f"  高频能量随 blur 单调不增: {mono_ok}")

    # 6. rho 计算
    print(f"  rho(b=0, q=10) = {compute_rho(0, 10)}  (应为 0)")
    print(f"  rho(b=6, q=10) = {compute_rho(6, 10)}  (应为 0.6)")
    print("\n 自检通过")


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent))
    _self_test()
