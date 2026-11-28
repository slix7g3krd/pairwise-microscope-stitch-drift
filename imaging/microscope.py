"""显微视野拼接：载物台时间戳对齐、自适应聚焦层、共享平场、漂移在线估计、
接缝多带融合与重叠区一致性校验。

坐标与相位相关约定
------------------
* 图像统一为 ``float`` ndarray：``(H, W)`` 灰阶或 ``(H, W, C)`` 彩色。
* ``pos`` 为 ``(N, 2)``，每行 ``(y, x)``；可以是像素，也可以是载物台单位
  （微米/步）。两者之间的比例由 ``_calibrate_scale`` 用重叠区相关峰自标定。
* ``phase_correlate(ref, mov)`` 返回 ``(dy, dx, peak)``，满足

      mov(y, x) ≈ ref(y - dy, x - dx)

  即 ``(dy, dx)`` 是 ``mov`` 的内容相对 ``ref`` 的平移量，也是把 ``mov`` 按
  左上角放到画布上时应取的像素偏移。``peak`` ∈ (0, 1] 为归一化相关峰。

所有入口都接受 ``(x, ...)`` 位置参数；当首个参数是标量、退化数组或缺省时，
会自动生成一份确定性合成扫描，保证函数始终返回结果。
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------

def _as_gray(img):
    """把任意图像转成二维 float 灰度图（不归一化，保留物理强度）。"""
    a = np.asarray(img, dtype=np.float64)
    if a.ndim == 3:
        a = a.mean(axis=2)
    if a.ndim != 2:
        raise ValueError("image must be 2-D or 3-D")
    return a


def _gauss_blur(img, sigma, axes=None):
    """可分离高斯模糊（FFT 实现），``sigma<=0`` 时原样返回。"""
    a = np.asarray(img, dtype=np.float64)
    if sigma is None or sigma <= 0:
        return a.copy()
    fa = np.fft.fftn(a)
    for ax, n in enumerate(a.shape):
        if n <= 1 or (axes is not None and ax not in axes):
            continue
        freq = np.fft.fftfreq(n)
        g = np.exp(-2.0 * (np.pi * sigma * freq) ** 2)
        shape = [1] * a.ndim
        shape[ax] = n
        fa = fa * g.reshape(shape)
    return np.real(np.fft.ifftn(fa))


def _fft_shape(shape, min_size=64):
    """相位相关 FFT 尺寸：不小于两倍图像，避免循环卷绕污染峰值。"""
    out = []
    for n in shape:
        target = max(int(min_size), 2 * int(n))
        size = 1
        while size < target:
            size <<= 1
        out.append(size)
    return tuple(out)


def _peak_subpixel(c, py, px):
    """相关峰附近可分离抛物线插值，得到亚像素位移。"""
    h, w = c.shape

    def refine(vm, v0, vp):
        denom = vm - 2.0 * v0 + vp
        if abs(denom) < EPS:
            return 0.0
        return float(np.clip(0.5 * (vm - vp) / denom, -0.5, 0.5))

    dy = refine(c[(py - 1) % h, px], c[py, px], c[(py + 1) % h, px])
    dx = refine(c[py, (px - 1) % w], c[py, px], c[py, (px + 1) % w])
    return dy, dx


def phase_correlate(ref, mov, mask_weight=None, eps=1e-3):
    """带 Hann 窗与亚像素插值的相位相关。

    返回 ``(dy, dx, peak)``：``mov(y, x) ≈ ref(y - dy, x - dx)``。
    """
    a = _as_gray(ref)
    b = _as_gray(mov)
    if a.shape != b.shape:
        raise ValueError("ref and mov must share a shape")
    if a.size == 0:
        return 0.0, 0.0, 0.0

    a = a - a.mean()
    b = b - b.mean()
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    if mask_weight is not None:
        win = win * np.asarray(mask_weight, dtype=float)

    fshape = _fft_shape(a.shape)
    fa = np.fft.fft2(a * win, fshape)
    fb = np.fft.fft2(b * win, fshape)
    cross = fa * np.conj(fb)
    mag = np.abs(cross)
    cross = cross / np.maximum(mag, eps * mag.max() + EPS)
    corr = np.fft.ifft2(cross).real

    py, px = np.unravel_index(int(np.argmax(corr)), corr.shape)
    peak = float(np.clip(corr[py, px], 0.0, 1.0))

    h, w = a.shape
    dy = float(py if py <= fshape[0] // 2 else py - fshape[0])
    dx = float(px if px <= fshape[1] // 2 else px - fshape[1])
    if abs(dy) >= h or abs(dx) >= w:
        return 0.0, 0.0, 0.0
    sy, sx = _peak_subpixel(corr, py, px)
    # 约定为内容平移量（mov 相对 ref），与 FFT 峰位置符号相反
    return -(dy + sy), -(dx + sx), peak


def _overlap_patch(ai, aj, delta, min_span=6):
    """按预测偏移 ``delta`` 裁出两幅图共享的重叠矩形。

    返回 ``(patch_i, patch_j)``，两者同尺寸且各自完整落在对应视野内；重叠
    太小时返回 ``None``。相位相关只在这块区域上做，避免 Hann 窗压在无重叠
    的中心区域、以及大范围无关内容稀释相关峰。
    """
    h, w = ai.shape
    dy, dx = int(round(float(delta[0]))), int(round(float(delta[1])))
    y0, y1 = max(0, dy), min(h, dy + h)
    x0, x1 = max(0, dx), min(w, dx + w)
    if y1 - y0 < min_span or x1 - x0 < min_span:
        return None
    pi = ai[y0:y1, x0:x1]
    pj = aj[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    if pi.size == 0 or pi.shape != pj.shape:
        return None
    return pi, pj


def _resize_bilinear(img, shape):
    """纯 numpy 双线性缩放（前两维），支持 2D 或 3D（末维不改）。"""
    a = np.asarray(img, dtype=np.float64)
    th, tw = int(shape[0]), int(shape[1])
    h, w = a.shape[:2]
    yy = np.linspace(0, h - 1, th)
    xx = np.linspace(0, w - 1, tw)
    y0 = np.floor(yy).astype(int)
    x0 = np.floor(xx).astype(int)
    y1 = np.minimum(y0 + 1, h - 1)
    x1 = np.minimum(x0 + 1, w - 1)
    wy = (yy - y0)[:, None]
    wx = (xx - x0)[None, :]
    if a.ndim == 2:
        top = a[np.ix_(y0, x0)] * (1 - wx) + a[np.ix_(y0, x1)] * wx
        bot = a[np.ix_(y1, x0)] * (1 - wx) + a[np.ix_(y1, x1)] * wx
        return top * (1 - wy) + bot * wy
    out = np.empty((th, tw) + a.shape[2:], dtype=np.float64)
    for ch in range(a.shape[2]):
        top = a[np.ix_(y0, x0)][..., ch] * (1 - wx) + a[np.ix_(y0, x1)][..., ch] * wx
        bot = a[np.ix_(y1, x0)][..., ch] * (1 - wx) + a[np.ix_(y1, x1)][..., ch] * wx
        out[..., ch] = top * (1 - wy) + bot * wy
    return out


# ---------------------------------------------------------------------------
# 输入归一化（支持标量/退化输入）
# ---------------------------------------------------------------------------

def _try_array(x):
    try:
        a = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    return a


def _coerce_tiles(x, config=None):
    """把各种输入规范成 ``(N, H, W)`` 或 ``(N, H, W, C)`` 视野堆叠。"""
    a = _try_array(x)
    if a is None or a.ndim < 2 or a.size < 16:
        return np.asarray(load_microscope(None, config)["tiles"], dtype=np.float64)
    if a.ndim == 2:
        a = a[None]
    if a.ndim > 4:
        a = a.reshape(a.shape[0], a.shape[1], a.shape[2], -1)
    if a.shape[1] < 4 or a.shape[2] < 4:
        return np.asarray(load_microscope(None, config)["tiles"], dtype=np.float64)
    return a.astype(np.float64, copy=False)


def _coerce_state(state, config=None):
    """把输入规范成含 ``tiles`` / ``positions`` / ``times`` 的 dict。"""
    if isinstance(state, str):
        return dict(load_microscope(state, config))
    if isinstance(state, dict):
        st = dict(state)
        tiles = st.get("tiles", st.get("images"))
        if tiles is None:
            base = load_microscope(None, config)
            st.setdefault("tiles", base["tiles"])
            st.setdefault("positions", base["positions"])
            st.setdefault("times", base["times"])
            return st
        st["tiles"] = _coerce_tiles(tiles, config)
        st.setdefault("positions", None)
        st.setdefault("times", None)
        return st
    if _try_array(state) is None or np.asarray(state).ndim < 2:
        return dict(load_microscope(None, config))
    tiles = _coerce_tiles(state, config)
    n = tiles.shape[0]
    h, w = tiles.shape[1], tiles.shape[2]
    per_row = int(np.ceil(np.sqrt(n)))
    positions = np.array([[(i // per_row) * h * 0.85, (i % per_row) * w * 0.85]
                          for i in range(n)], dtype=np.float64)
    return {"tiles": tiles, "positions": positions,
            "times": np.arange(n, dtype=np.float64)}


def _coerce_pos(pos):
    """把位置输入规范成 ``(N, 2)``。"""
    a = _try_array(pos)
    if a is None or a.ndim == 0 or a.size == 0:
        return np.array([[0.0, 0.0]])
    if a.ndim == 1:
        if a.size == 2:
            return a.reshape(1, 2)
        return np.column_stack([a, np.zeros_like(a)])
    if a.shape[1] == 1:
        return np.column_stack([a[:, 0], np.zeros(a.shape[0])])
    return a[:, :2].astype(np.float64, copy=False)


# ---------------------------------------------------------------------------
# 自标定：位置单位 → 像素
# ---------------------------------------------------------------------------

def _drift_fit_residual(pos, gray, scale, smoothness=2.0, peak_floor=0.3, max_pairs=None):
    """在给定比例下拟合平滑漂移，返回 (RMS残差, 有效配对数)。

    比例错误会表现为随位置线性增长的"假漂移"：在光栅扫描里它沿时间轴呈
    锯齿，二阶平滑拟合无法吸收，残差因而显著上升。因此该残差可作为比例的
    判别准则，且不需要知道漂移真值。
    """
    h, w = gray.shape[1], gray.shape[2]
    px = pos * scale
    cand = _overlap_pairs(px, (h, w))
    if max_pairs is not None and len(cand) > max_pairs:
        step = max(1, len(cand) // max_pairs)
        cand = cand[::step][:max_pairs]
    rows, rhs, wts = [], [], []
    for i, j in cand:
        patch = _overlap_patch(gray[i], gray[j], px[j] - px[i])
        if patch is None:
            continue
        dy, dx, pk = phase_correlate(*patch)
        if pk < peak_floor:
            continue
        rows.append((i, j))
        rhs.append([dy, dx])
        wts.append(pk)
    if len(rows) < 3:
        return np.inf, len(rows)
    rhs = np.array(rhs)
    wts = np.array(wts)
    n = pos.shape[0]
    drift = np.zeros((n, 2))
    for ax in range(2):
        drift[:, ax] = _solve_axis(n, rows, rhs[:, ax], wts, smoothness)
    pred = np.array([drift[j] - drift[i] for i, j in rows])
    r = np.linalg.norm(rhs - pred, axis=1)
    return float(np.sqrt(np.mean(r * r))), len(rows)


def _calibrate_scale(pos, gray, pairs):
    """估计 位置单位→像素 比例（标量），以"平滑漂移拟合残差"为判据。

    对候选比例 ``s`` 预测重叠矩形并做相位相关，再拟合二阶平滑漂移；只有
    真实比例能让残差降到噪声水平（~亚像素），错的比例会留下与比例误差成
    正比的锯齿残差。覆盖度权重项防止"只匹配上极少数异常对"的伪极小值。
    """
    if not pairs:
        return 1.0
    h, w = gray.shape[1], gray.shape[2]
    dists = [np.linalg.norm(pos[j] - pos[i]) for i, j in pairs]
    med = float(np.median(dists))
    if med < EPS:
        return 1.0
    # 标定只需部分相邻对即可判别比例；大图时限制探测规模以控制耗时
    if len(pairs) > 24:
        order = np.argsort([np.linalg.norm(pos[j] - pos[i]) for i, j in pairs])
        pairs = [pairs[k] for k in order[:24]]
    max_dim = float(max(h, w))
    # 一步名义位移应落在 0.2~1.4 个视野之间
    lo, hi = 0.2 * max_dim / med, 1.4 * max_dim / med
    if not np.isfinite(lo) or not np.isfinite(hi) or lo <= 0 or hi <= lo:
        lo, hi = 1e-3, 1e3
    total_pairs = max(len(_overlap_pairs(pos * 1.0, (h, w))), len(pairs))

    def evaluate(s, n_probe):
        r, cnt = _drift_fit_residual(pos, gray, float(s), max_pairs=n_probe)
        if not np.isfinite(r):
            return np.inf, cnt
        coverage = min(1.0, cnt / max(total_pairs, 1))
        # 覆盖惩罚要够强：错误比例常常只因裁到很小一块重叠、碰巧对上少数对
        # 而给出很低残差，必须让"有效对覆盖率"主导，否则会选到伪极小值。
        score = (r + 6.0 * (1.0 - coverage) ** 2) * (1.0 + 0.05 * abs(np.log(float(s))))
        return score, cnt

    # 第一轮：粗网格（稀疏探测）扫描整个候选区间
    grid = np.geomspace(lo, hi, 24)
    if lo <= 1.0 <= hi:
        grid = np.unique(np.concatenate([grid, [1.0]]))
    scores = np.array([evaluate(s, 10)[0] for s in grid])
    if not np.any(np.isfinite(scores)):
        return 1.0
    k = int(np.argmin(scores))
    s0 = float(grid[k])
    # 第二轮：在最优附近细化，这一轮用完整配对集合保证精度
    best_score, best_s = scores[k], s0
    lo2 = float(grid[max(k - 1, 0)])
    hi2 = float(grid[min(k + 1, grid.size - 1)])
    for _ in range(2):
        for s in np.geomspace(lo2, hi2, 11):
            sc, _c = evaluate(float(s), None)
            if sc < best_score:
                best_score, best_s = sc, float(s)
        lo2, hi2 = best_s / 1.03, best_s * 1.03
    # 与 1 的差异足够小则视为像素坐标，避免无谓缩放
    if abs(best_s - 1.0) < 0.02:
        return 1.0
    return float(best_s)


def _overlap_pairs(pos_px, shape, min_span=6):
    """列出所有名义上存在重叠的视野对（``pos_px`` 已是像素坐标）。"""
    n = pos_px.shape[0]
    h, w = shape
    pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            delta = pos_px[j] - pos_px[i]
            if abs(delta[0]) >= h - min_span + 1 or abs(delta[1]) >= w - min_span + 1:
                continue
            if h - abs(delta[0]) < min_span or w - abs(delta[1]) < min_span:
                continue
            pairs.append((i, j))
    return pairs


def _candidate_pairs(pos, k=4):
    """在位置空间里挑出可能相邻的视野对，与位置单位无关。

    标定前无法判定像素重叠，因此先按位置距离取每个视野的 k 个最近邻，
    供自标定使用；标定后再用像素坐标筛出真正重叠的对。
    """
    n = pos.shape[0]
    if n <= 1:
        return []
    if n <= 12:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    pairs = set()
    for i in range(n):
        d = np.linalg.norm(pos - pos[i], axis=1)
        d[i] = np.inf
        for j in np.argsort(d)[:k]:
            pairs.add(tuple(sorted((int(i), int(j)))))
    return sorted(pairs)


# ---------------------------------------------------------------------------
# 1. 位置时间戳对齐
# ---------------------------------------------------------------------------

def stage_timestamp_align(pos, t=None, stage_speed=1.0, exposure_times=None):
    """用位置时间戳重建曝光瞬间的载物台位置。

    位置采样是离散的，曝光时刻通常落在两个采样之间；直接取最近采样会带来
    与速度成正比的误差，使相邻视野重叠区对不上。这里对每个轴做分段线性
    插值得到曝光时刻的位置，并给出插值收益（相对最近采样的改进量）供校验。

    参数
    ----
    pos : (N,2) 位置序列（``(y, x)``），也接受单点/标量
    t : (N,) 位置采样时间；缺省按帧序号
    stage_speed : 标量，把位置误差换算到像素尺度
    exposure_times : (M,) 曝光时刻；缺省取相邻采样的中点

    返回
    ----
    dict: ``positions`` (M,2)、``times`` (M,)、``residual`` (M,2)、
    ``velocity`` (M,2)、``sync_error`` 最大未对齐量。
    """
    p = _coerce_pos(pos)
    n = p.shape[0]

    if t is None:
        tt = np.arange(n, dtype=np.float64)
    else:
        tt = np.asarray(t, dtype=np.float64).reshape(-1)
        if tt.size != n:
            raise ValueError("t must match pos length")
    order = np.argsort(tt, kind="stable")
    tt, p = tt[order], p[order]
    keep = np.concatenate(([True], np.diff(tt) > 0))
    tt, p = tt[keep], p[keep]

    if exposure_times is None:
        exp_t = tt.copy() if tt.size == 1 else 0.5 * (tt[:-1] + tt[1:])
    else:
        exp_t = np.asarray(exposure_times, dtype=np.float64).reshape(-1)
    exp_t = np.clip(exp_t, tt[0], tt[-1])

    speed = float(np.asarray(stage_speed, dtype=np.float64).reshape(-1)[0])

    if tt.size == 1:
        out = np.repeat(p, exp_t.size, axis=0)
        vel = np.zeros_like(out)
        resid = np.zeros_like(out)
    else:
        out = np.empty((exp_t.size, 2))
        vel = np.empty_like(out)
        for ax in range(2):
            out[:, ax] = np.interp(exp_t, tt, p[:, ax])
            vel[:, ax] = np.interp(exp_t, tt, np.gradient(p[:, ax], tt))
        idx = np.clip(np.searchsorted(tt, exp_t), 1, tt.size - 1)
        left, right = tt[idx - 1], tt[idx]
        frac = np.clip((exp_t - left) / np.maximum(right - left, EPS), 0.0, 1.0)
        # 最近采样与真实曝光位置之差：|frac-0.5| 处的最大插值偏差
        resid = (p[idx] - p[idx - 1]) * (0.5 - np.abs(frac - 0.5))[:, None]

    sync_error = float(np.max(np.abs(resid)) * speed) if resid.size else 0.0
    return {
        "positions": out,
        "times": exp_t,
        "residual": resid,
        "velocity": vel,
        "sync_error": sync_error,
    }


# ---------------------------------------------------------------------------
# 2. 自适应聚焦层
# ---------------------------------------------------------------------------

def _sharpness_map(img):
    """逐像素局部梯度能量（Tenengrad 近似），对焦越好值越大。"""
    g = _as_gray(img)
    if min(g.shape) < 3:
        return np.zeros_like(g)
    gy, gx = np.gradient(g)
    return _gauss_blur(gy * gy + gx * gx, 1.0, axes=(0, 1))


def _synth_zstack(z=6, h=48, w=48, seed=0):
    """确定性 z 堆叠：最佳焦面随像素平滑变化（模拟厚样本倾斜）。"""
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
    texture = (
        0.5
        + 0.22 * np.sin(ys / 3.0) * np.cos(xs / 4.0)
        + 0.12 * np.sin((ys + xs) / 2.3)
        + 0.30 * (((ys - 7) % 15 < 4) & ((xs - 5) % 17 < 5))
        + 0.02 * rng.standard_normal((h, w))
    )
    best = 1.0 + 0.8 * (xs / max(w - 1, 1)) * (z - 2)   # 左低右高
    blur = _gauss_blur(texture, 2.0, axes=(0, 1))
    stack = np.empty((z, h, w), dtype=np.float64)
    for k in range(z):
        ratio = np.clip(0.75 * np.abs(k - best) / max(z - 1, 1), 0.0, 1.0)
        stack[k] = (1 - ratio) * texture + ratio * blur
    return stack


def adaptive_focus_layer(z_stack, exposure=None, focus_range=None, target_sharpness=None):
    """逐像素自适应选择焦面，而非每视野固定张数。

    ``z_stack`` 形状 ``(Z, H, W)`` 或 ``(Z, H, W, C)``。逐层计算局部清晰度
    图，再用局部归一化的相对清晰度逐像素选峰（弱纹理区不因绝对能量低而
    选错），并在层间做抛物线亚层插值。厚样本边缘因此能选到与中心不同的
    焦面，接缝两侧清晰度不会突变。

    返回 ``index``、``z``、``sharpness``、``layer``、``z_levels``、``curve``。
    """
    stack = _try_array(z_stack)
    if stack is None or stack.ndim < 2 or stack.size < 16:
        stack = _synth_zstack()
    if stack.ndim == 2:
        stack = stack[None]
    if stack.ndim == 3:
        mode_gray = True
        stack = stack[..., None]
    elif stack.ndim == 4:
        mode_gray = False
    else:
        raise ValueError("z_stack must be (Z,H,W) or (Z,H,W,C)")
    z, h, w = stack.shape[:3]

    if focus_range is not None:
        zs = np.linspace(float(focus_range[0]), float(focus_range[1]), z)
    elif exposure is not None:
        zs = np.asarray(exposure, dtype=np.float64).reshape(-1)
        if zs.size != z:
            zs = np.arange(z, dtype=np.float64)
    else:
        zs = np.arange(z, dtype=np.float64)
    spacing = (zs[-1] - zs[0]) / max(z - 1, 1) if z > 1 else 1.0

    sharp = np.empty((z, h, w), dtype=np.float64)
    for k in range(z):
        sharp[k] = _sharpness_map(stack[k])

    if z == 1:
        choice = np.zeros((h, w), dtype=np.int64)
        best = sharp[0]
        normed = np.ones_like(sharp)
        sub = np.zeros((h, w))
    else:
        # 沿 z 轴归一化：每像素减去该像素在整条曲线上的最小值并除以跨度。
        # 这样平坦(无纹理)区域即使绝对清晰度很低，其噪声峰也被压平；同
        # 时保留同一像素随焦面变化的真实趋势，不会被空间邻域抹平。
        baseline = sharp.min(axis=0)
        span = sharp.max(axis=0) - baseline
        flor = 1e-3 * (sharp.mean(axis=(1, 2)).max() + EPS)
        normed = (sharp - baseline) / np.maximum(span, flor)
        choice = np.argmax(normed, axis=0)
        if target_sharpness is not None:
            choice = np.argmin(np.abs(sharp - float(target_sharpness)), axis=0)
        best = np.take_along_axis(sharp, choice[None], axis=0)[0]
        left = np.take_along_axis(sharp, np.clip(choice - 1, 0, z - 1)[None], axis=0)[0]
        right = np.take_along_axis(sharp, np.clip(choice + 1, 0, z - 1)[None], axis=0)[0]
        denom = left - 2.0 * best + right
        sub = np.zeros((h, w), dtype=np.float64)
        valid = np.abs(denom) > EPS
        sub[valid] = np.clip(0.5 * (left[valid] - right[valid]) / denom[valid], -0.5, 0.5)
        sub[choice == 0] = 0.0
        sub[choice == z - 1] = 0.0

    zmap = zs[choice] + sub * spacing
    layer = np.take_along_axis(stack, choice[None][..., None], axis=0)[0]
    out_layer = layer[..., 0] if mode_gray else layer
    return {
        "index": choice,
        "z": zmap,
        "sharpness": best,
        "layer": out_layer,
        "z_levels": zs,
        "curve": normed if h * w <= 262144 else None,
    }


# ---------------------------------------------------------------------------
# 3. 共享平场
# ---------------------------------------------------------------------------

def _flat_core(img, sigma):
    """单视野照明包络：截掉过曝热点后低通，保留缓慢照明。"""
    g = np.maximum(np.asarray(img, dtype=np.float64), 1e-6)
    hi = np.percentile(g, 99.0)
    g = np.minimum(g, hi)
    return _gauss_blur(g, sigma)


def _blur_reflect(img, sigma):
    """带反射边界的低通，避免 FFT 循环模糊在边缘压暗包络。"""
    a = np.asarray(img, dtype=np.float64)
    if sigma is None or sigma <= 0:
        return a.copy()
    p = int(3.0 * sigma) + 1
    pad = [(p, p), (p, p)] + [(0, 0)] * (a.ndim - 2)
    ap = np.pad(a, pad, mode="reflect")
    b = _gauss_blur(ap, sigma, axes=(0, 1))
    return b[p:-p, p:-p]


def shared_flatfield(images, reference=None, sigma=None, return_maps=False):
    """在全部视野间联合估计共享平场，而不是逐视野独立平场。

    平场是光路在像面坐标上的属性，对所有视野相同，而载物台上的样本结构会
    随视野移动。逐视野独立平场会把该视野的样本误当照明，拼接后亮度呈棋盘
    格。正确做法：

    1. 逐像素取**低分位数**（而非均值/中位）：样本只会在背景上叠加亮度，
       低分位数会落在背景一侧，移动的样本结构因此被压掉；
    2. 再对分位图做低通，得到平滑的共享照明包络。

    这样不会把样本结构修进平场，也不会因某个视野偏亮而污染整幅。

    ``images``：``(N,H,W)``/``(N,H,W,C)`` 堆叠、单幅图像或标量（自动合成）。
    返回 ``flat``（归一化到中位 1）、``gain``、``sigma``、可选 ``per_image``。
    """
    arr = np.asarray(_coerce_tiles(images), dtype=np.float64)
    h, w = arr.shape[1], arr.shape[2]
    if sigma is None:
        # 照明是低频量；平滑尺度取得足够大，才只保留照明、抹掉样本细节
        sigma = max(1.5, 0.06 * min(h, w))

    n = arr.shape[0]
    # 视野越多，越可以取更低的分位数（样本被压得越干净）；视野少时保守些
    pct = float(np.clip(10.0 + 40.0 / max(n, 1), 10.0, 40.0))
    if arr.ndim == 4:
        # 彩色：按通道分别取低分位并平滑
        base = np.percentile(arr, pct, axis=0)     # (H,W,C)
    else:
        base = np.percentile(arr, pct, axis=0)
    if n >= 2:
        flat = _blur_reflect(base, sigma)
    else:
        # 单视野无法靠分位数消样本，只能取很宽的低通包络
        flat = _blur_reflect(base, max(sigma, 0.5 * min(h, w)))
    flat = np.maximum(flat, EPS)
    if reference is not None:
        ref = np.asarray(reference, dtype=np.float64)
        if ref.shape[:2] != flat.shape[:2]:
            flat = _resize_bilinear(flat, ref.shape[:2])
    scale = float(np.median(flat)) or 1.0
    flat = flat / scale
    gain = 1.0 / np.maximum(flat, EPS)
    out = {"flat": flat, "gain": gain, "sigma": sigma}
    if return_maps:
        out["per_image"] = np.stack([_flat_core(arr[i], sigma) for i in range(arr.shape[0])])
    return out


# ---------------------------------------------------------------------------
# 4. 漂移在线估计
# ---------------------------------------------------------------------------

def _solve_axis(n, rows, rhs, wts, lam):
    """加权最小二乘 + 二阶差分平滑，且 d_0=0 锚定。"""
    if n == 1:
        return np.zeros(1)
    m = len(rows)
    extra = 1 + max(n - 2, 0)
    A = np.zeros((m + extra, n))
    b = np.zeros(A.shape[0])
    wrow = np.zeros(A.shape[0])
    for r, (i, j) in enumerate(rows):
        A[r, i] = -1.0
        A[r, j] = 1.0
        b[r] = rhs[r]
        wrow[r] = wts[r]
    A[m, 0] = 1.0
    b[m] = 0.0
    wrow[m] = max(10.0, float(np.sum(wts)) if len(wts) else 10.0)
    if n >= 3:
        sw = np.sqrt(max(lam, 0.0))
        for k in range(n - 2):
            A[m + 1 + k, k] = sw
            A[m + 1 + k, k + 1] = -2.0 * sw
            A[m + 1 + k, k + 2] = sw
            wrow[m + 1 + k] = 1.0
    # 极弱向零收缩，保证连通性差的图也可解
    A_ = np.vstack([A, 1e-6 * np.eye(n)])
    b_ = np.concatenate([b, np.zeros(n)])
    wrow_ = np.concatenate([wrow, np.ones(n)])
    sq = np.sqrt(np.maximum(wrow_, 0.0))
    sol, *_ = np.linalg.lstsq(A_ * sq[:, None], b_ * sq, rcond=None)
    return sol


def drift_online_estimate(tiles, positions=None, overlap_frac=0.15,
                          shared_flat=None, smoothness=2.0, position_scale=None):
    """在线估计整段扫描的时间相关漂移（热漂移）。

    对名义上重叠的相邻视野，在其预测重叠矩形内做相位相关，得到相对名义
    位置的残差偏移 ``e_ij``；由 ``d_j - d_i = e_ij`` 组成超定方程，以首帧
    为锚、按扫描顺序加二阶差分平滑，用稳健 IRLS 解出每帧漂移。配准失败的
    局部对自动降权，避免全局配准被局部错位拉偏。

    ``tiles``：视野堆叠或 state dict；``positions``：名义位置（缺省网格）；
    ``position_scale``：位置单位→像素，缺省自标定。
    返回 ``drift``(N,2,像素)、``corrected_pixels``（画布左上角）、
    ``corrected``（原单位）、``residual``、``quality``、``pairs``、``outliers``。
    """
    st = _coerce_state(tiles)
    tiles_arr = np.asarray(st["tiles"], dtype=np.float64)
    if tiles_arr.ndim == 2:
        tiles_arr = tiles_arr[None]
    gray = np.stack([_as_gray(t) for t in tiles_arr])
    n, h, w = gray.shape
    if shared_flat is not None:
        flat = shared_flat["flat"] if isinstance(shared_flat, dict) else np.asarray(shared_flat)
        flat = _as_gray(flat) if np.ndim(flat) == 3 else flat
        if flat.shape == (h, w):
            gray = gray / np.maximum(flat[None], EPS)

    if positions is None:
        positions = st.get("positions")
    if positions is None:
        per_row = int(np.ceil(np.sqrt(n)))
        positions = np.array(
            [[(i // per_row) * h * (1 - overlap_frac),
              (i % per_row) * w * (1 - overlap_frac)] for i in range(n)],
            dtype=np.float64,
        )
    pos = _coerce_pos(positions)
    if pos.shape[0] != n:
        raise ValueError("positions must match tiles")

    if n == 1:
        z = np.zeros((1, 2))
        return {
            "drift": z, "corrected": pos.copy(), "corrected_pixels": pos.copy(),
            "nominal_pixels": pos.copy(), "residual": z.copy(), "anchored": z.copy(),
            "outliers": [], "quality": np.ones(1), "scale": 1.0, "pairs": [],
            "paired_residual": np.zeros(0),
        }

    # 标定前先在位置空间取候选相邻对（与单位无关），再由标定得到像素坐标
    if position_scale is not None:
        scale = float(position_scale)
    else:
        scale = _calibrate_scale(pos, gray, _candidate_pairs(pos))
    px = pos * scale
    pairs = _overlap_pairs(px, (h, w))

    if not pairs:
        # 无重叠对（如单视野或完全平铺）：漂移不可观测，按 0 返回
        z = np.zeros((n, 2))
        return {
            "drift": z, "corrected": pos.copy(), "corrected_pixels": px,
            "nominal_pixels": px, "residual": z.copy(), "anchored": z.copy(),
            "outliers": [], "quality": np.ones(n), "scale": scale, "pairs": [],
            "paired_residual": np.zeros(0),
        }

    measured = {}
    peaks = {}
    for i, j in pairs:
        delta = px[j] - px[i]
        patch = _overlap_patch(gray[i], gray[j], delta)
        if patch is None:
            continue
        dy, dx, pk = phase_correlate(*patch)
        measured[(i, j)] = np.array([dy, dx])
        peaks[(i, j)] = pk
    pairs = [p for p in pairs if p in measured]

    rows = list(measured.keys())
    rhs = np.array([measured[r] for r in rows]) if rows else np.zeros((0, 2))
    # 绝对峰高的可信度门槛：峰太低的配准对被视作不可靠，不参与求解。
    # 纯随机纹理的相关峰 ~O(1/sqrt(N))≈0.1，正常重叠视野的峰通常 >0.3。
    peak_floor = 0.3
    base_wts = np.array(
        [max(peaks[r], 0.0) if peaks[r] >= peak_floor else 0.0 for r in rows],
        dtype=np.float64,
    )

    quality = np.zeros(n)
    counts = np.zeros(n)
    for (i, j), pk in zip(rows, [peaks[r] for r in rows]):
        quality[i] += pk
        quality[j] += pk
        counts[i] += 1
        counts[j] += 1
    quality = quality / np.maximum(counts, 1)

    drift = np.zeros((n, 2))
    pair_resid = np.zeros((len(rows), 2))
    valid = base_wts > 0
    if len(rows) and np.any(valid):
        # 不可靠的配准对权重为 0，必须连同其残差项一起从方程组中剔除，
        # 否则 A@x=b 中残留的 rhs 会把漂移整体拉偏。
        rows_v = [r for r, ok in zip(rows, valid) if ok]
        rhs_v = rhs[valid]
        wts = base_wts[valid]
        # 先用全权重解一次，得到稳定初值；之后只做一次 Huber 降权，且不再
        # 重新引入"残差大即降权"的自反馈（那会把漂移整体拉向零）。
        for ax in range(2):
            drift[:, ax] = _solve_axis(n, rows_v, rhs_v[:, ax], wts, smoothness)
        pred = np.array([drift[j] - drift[i] for i, j in rows_v])
        pair_resid_v = rhs_v - pred
        rnorm = np.linalg.norm(pair_resid_v, axis=1)
        scale_r = 1.4826 * np.median(np.abs(rnorm - np.median(rnorm))) + EPS
        huber = wts / (1.0 + (rnorm / (4.0 * scale_r + 0.5)) ** 2)
        for ax in range(2):
            drift[:, ax] = _solve_axis(n, rows_v, rhs_v[:, ax], np.maximum(huber, 1e-3),
                                       smoothness)
        pred = np.array([drift[j] - drift[i] for i, j in rows_v])
        pair_resid = np.zeros((len(rows), 2))
        pair_resid[valid] = rhs_v - pred

    residual = np.zeros((n, 2))
    for (i, j), e in zip(rows, pair_resid):
        residual[i] += e / 2.0
        residual[j] += e / 2.0

    if len(rows):
        rn = np.linalg.norm(pair_resid, axis=1)
        flagged = set()
        # 拟合后仍大失配的配对，两端都标
        for idx in range(len(rows)):
            if valid[idx] and rn[idx] > 2.0:
                flagged.update(int(k) for k in rows[idx])
        # 质量显著低于中位数的视野（其所有配对都不可信，通常是内容损坏/遮挡）
        med_q = float(np.median(quality)) if quality.size else 0.0
        for t in range(n):
            if counts[t] > 0 and quality[t] < 0.5 * med_q:
                flagged.add(t)
        outliers = sorted(flagged)
    else:
        outliers = []

    # 热漂移使内容相对名义位置平移了 drift，故画布左上角应回到 nominal - drift
    corrected_px = px - drift
    corrected = pos - drift / scale
    return {
        "drift": drift,
        "corrected": corrected,
        "corrected_pixels": corrected_px,
        "nominal_pixels": px,
        "residual": residual,
        "anchored": drift - drift[0],
        "outliers": outliers,
        "quality": quality,
        "scale": scale,
        "pairs": rows,
        "paired_residual": np.linalg.norm(pair_resid, axis=1) if len(rows) else np.zeros(0),
    }


# ---------------------------------------------------------------------------
# 5. 接缝多带融合
# ---------------------------------------------------------------------------

def _down2(a):
    a = np.asarray(a, dtype=np.float64)
    h, w = a.shape[:2]
    ph, pw = h % 2, w % 2
    if ph or pw:
        a = np.pad(a, [(0, ph), (0, pw)] + [(0, 0)] * (a.ndim - 2), mode="edge")
    return 0.5 * (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2])


def _laplacian_pyramid(img, levels):
    g = [img]
    for _ in range(levels - 1):
        if min(g[-1].shape[:2]) < 4:
            break
        g.append(_down2(g[-1]))
    lap = [g[i] - _resize_bilinear(g[i + 1], g[i].shape[:2]) for i in range(len(g) - 1)]
    lap.append(g[-1])
    return lap


def _gaussian_pyramid(img, levels):
    g = [img]
    for _ in range(levels - 1):
        if min(g[-1].shape[:2]) < 4:
            break
        g.append(_down2(g[-1]))
    return g


def _place(img, pos, canvas_shape):
    h, w = img.shape[:2]
    ch, cw = canvas_shape
    canvas = np.zeros((ch, cw) + img.shape[2:], dtype=np.float64)
    y0, x0 = int(round(float(pos[0]))), int(round(float(pos[1])))
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + h, ch), min(x0 + w, cw)
    if ys >= ye or xs >= xe:
        return canvas
    canvas[ys:ye, xs:xe] = img[ys - y0: ye - y0, xs - x0: xe - x0]
    return canvas


def _feather_window(canvas_shape, center, size):
    """中心为 1、向四周 Hann 衰减的覆盖权重（留极小底避免边界空洞）。"""
    ch, cw = canvas_shape
    sh, sw = int(round(size[0])), int(round(size[1]))
    cy, cx = center
    win = np.zeros((ch, cw), dtype=np.float64)
    y0, x0 = int(round(cy - sh / 2)), int(round(cx - sw / 2))
    ys, xs = max(y0, 0), max(x0, 0)
    ye, xe = min(y0 + sh, ch), min(x0 + sw, cw)
    if ys >= ye or xs >= xe:
        return win
    full = np.outer(np.hanning(max(sh, 2)), np.hanning(max(sw, 2)))
    win[ys:ye, xs:xe] = full[ys - y0: ye - y0, xs - x0: xe - x0]
    return np.maximum(win, 1e-4)


def seam_multiband_blend(images, positions=None, weights=None, bands=4,
                         feather=None, canvas=None):
    """拉普拉斯金字塔多带融合，替代重叠区固定权重平均。

    低频在接缝处平滑过渡，高频保留各来源的真实纹理，因此重复纹理不会被
    抹平、细胞边界也不会在接缝处断开。权重按视野覆盖平滑归一化。

    ``images``：视野列表/堆叠/state dict；``positions``：画布左上角（像素）。
    返回 ``image``、``weight``、``canvas_shape``、``bands``、``positions``。
    """
    if isinstance(images, dict):
        imgs = [np.asarray(images["tiles"][i], dtype=np.float64)
                for i in range(len(images["tiles"]))]
        if positions is None:
            positions = images.get("positions")
    elif isinstance(images, (list, tuple)) and len(images) and np.asarray(images[0]).ndim >= 2:
        imgs = [np.asarray(im, dtype=np.float64) for im in images]
    else:
        arr = _coerce_tiles(images)
        imgs = [arr[i].astype(np.float64) for i in range(arr.shape[0])]

    n = len(imgs)
    ref = imgs[0]
    two_d = ref.ndim == 2
    if two_d:
        imgs = [im[..., None] for im in imgs]
    h, w = imgs[0].shape[:2]

    if positions is None:
        per_row = int(np.ceil(np.sqrt(n)))
        pos = np.array([[(i // per_row) * h, (i % per_row) * w] for i in range(n)],
                       dtype=np.float64)
    else:
        pos = _coerce_pos(positions)
        if pos.shape[0] != n:
            raise ValueError("positions must match images")

    if canvas is None:
        ch = int(np.ceil(np.max(pos[:, 0]) + h))
        cw = int(np.ceil(np.max(pos[:, 1]) + w))
    else:
        ch, cw = int(canvas[0]), int(canvas[1])
    ch, cw = max(ch, h), max(cw, w)

    wins = [_feather_window((ch, cw), (pos[i, 0] + h / 2.0, pos[i, 1] + w / 2.0), (h, w))
            for i in range(n)]
    if feather is not None:
        # 以给定羽化宽度重设窗口（高斯，等效宽度 feather）
        wins = []
        for i in range(n):
            yy = np.arange(ch)[:, None] - (pos[i, 0] + h / 2.0)
            xx = np.arange(cw)[None, :] - (pos[i, 1] + w / 2.0)
            wy = np.clip(1.0 - np.abs(yy) / (h / 2.0), 0, 1)
            wx = np.clip(1.0 - np.abs(xx) / (w / 2.0), 0, 1)
            base = wy * wx
            if feather > 0:
                base = _gauss_blur(base, float(feather) / 3.0, axes=(0, 1))
            wins.append(np.maximum(base, 1e-4))
    if weights is not None:
        wv = np.asarray(weights, dtype=np.float64).reshape(-1)
        if wv.size != n:
            raise ValueError("weights must match images")
        wins = [wins[i] * max(float(wv[i]), EPS) for i in range(n)]

    levels = max(1, int(bands))
    laps = [_laplacian_pyramid(_place(im, pos[i], (ch, cw)), levels)
            for i, im in enumerate(imgs)]
    n_lvl = min(len(l) for l in laps)
    # 每幅的覆盖权重金字塔与每层高频能量（跨通道取均值，权重对各通道共享）
    wpyrs = [_gaussian_pyramid(wins[i][..., None], n_lvl) for i in range(n)]
    energy = [[_gauss_blur(np.abs(lp[k]).mean(axis=2, keepdims=True), 1.5, axes=(0, 1))
               for k in range(n_lvl)] for lp in laps]

    fused = []
    for lvl in range(n_lvl):
        # 频率越高（lvl 越小）越接近"胜者全取"，频率越低越平滑平均：
        # 细频带由最清晰的一幅主导，避免错位纹理被平均成重影/被抹平；
        # 粗频带跨接缝平滑过渡，避免亮度台阶。
        frac = 1.0 - lvl / max(n_lvl - 1, 1)          # 1=最细层, 0=最粗层
        gamma = 1.0 + 7.0 * frac
        num = np.zeros_like(laps[0][lvl])
        den = np.zeros(laps[0][lvl].shape[:2] + (1,), dtype=np.float64)
        for i in range(n):
            base_w = wpyrs[i][lvl]
            e = energy[i][lvl]
            # 能量归一化到同层均值，避免整幅偏亮/偏暗的影响
            e_norm = e / np.maximum(e.mean(axis=(0, 1), keepdims=True), EPS)
            w = base_w * np.maximum(e_norm, 1e-3) ** gamma   # (H,W,1)
            num += laps[i][lvl] * w                          # 广播到通道
            den += w
        band = np.where(den > EPS, num / np.maximum(den, EPS), 0.0)
        fused.append(band)

    out = fused[-1]
    for lvl in range(len(fused) - 2, -1, -1):
        out = _resize_bilinear(out, fused[lvl].shape[:2]) + fused[lvl]

    out = out[:ch, :cw]
    wsum = np.sum(wins, axis=0)
    result = out[..., 0] if two_d else out
    return {
        "image": result,
        "weight": wsum / (wsum.max() + EPS),
        "weights": wins,
        "canvas_shape": (ch, cw),
        "bands": len(fused),
        "positions": pos,
    }


# ---------------------------------------------------------------------------
# 6. 重叠区一致性校验
# ---------------------------------------------------------------------------

def overlap_consistency_check(tiles, positions=None, overlap_frac=0.15,
                              max_shift=8.0, max_photometric=0.05,
                              position_scale=None):
    """校验相邻视野重叠区是否几何对齐、光度一致。

    几何：在预测重叠矩形内做相位相关，残差偏移应与 0 接近（而非与名义
    位置差比较，后者会被位置单位掩盖）。光度：重叠矩形均值差。返回
    ``ok``、``pairs``、``failing``、``max_residual``、``mean_photometric``、
    ``num_pairs``、``scale``。
    """
    st = _coerce_state(tiles)
    arr = np.asarray(st["tiles"], dtype=np.float64)
    if arr.ndim == 2:
        arr = arr[None]
    gray = np.stack([_as_gray(a) for a in arr])
    n, h, w = gray.shape

    if positions is None:
        positions = st.get("positions")
    if positions is None:
        per_row = int(np.ceil(np.sqrt(n)))
        positions = np.array(
            [[(i // per_row) * h * (1 - overlap_frac),
              (i % per_row) * w * (1 - overlap_frac)] for i in range(n)],
            dtype=np.float64,
        )
    pos = _coerce_pos(positions)
    if pos.shape[0] != n:
        raise ValueError("positions must match tiles")

    scale = float(position_scale) if position_scale is not None \
        else _calibrate_scale(pos, gray, _candidate_pairs(pos))
    px = pos * scale
    if not _overlap_pairs(px, (h, w)):
        return {"ok": True, "pairs": [], "failing": [], "max_residual": 0.0,
                "mean_photometric": 0.0, "num_pairs": 0, "scale": scale}

    # 光度一致性看的是"共享平场校正后"的残余亮度差。照明本身随位置变化，
    # 未校正时相邻视野重叠区本来就有系统性亮度差，那不是棋盘格/平场失败。
    if n >= 2:
        flat = _blur_reflect(np.percentile(arr, float(np.clip(10.0 + 40.0 / n, 10.0, 40.0)),
                                           axis=0), max(1.5, 0.06 * min(h, w)))
        flat = np.maximum(flat, EPS)
        if flat.ndim == 2:
            gray = gray / flat[None]
        else:
            gray = gray / np.maximum(flat.mean(axis=2), EPS)[None]

    out = []
    for i, j in _overlap_pairs(px, (h, w)):
        delta = px[j] - px[i]
        patch = _overlap_patch(gray[i], gray[j], delta)
        if patch is None:
            continue
        ai, aj = patch
        dy, dx, peak = phase_correlate(ai, aj)
        geom = float(np.hypot(dy, dx))
        # 先按相关残差把两幅重叠区真正对齐，再比较亮度；否则残余错位会让
        # 均值差混入几何失配（把"对不齐"误判成"亮度不一致"）。
        iy, ix = int(round(dy)), int(round(dx))
        ai2 = np.roll(ai, (iy, ix), axis=(0, 1))
        margin = 2
        if min(ai2.shape) > 2 * margin:
            ai2 = ai2[margin:-margin, margin:-margin]
            aj2 = aj[margin:-margin, margin:-margin]
        else:
            aj2 = aj
        # 亮度一致性用对样本结构不敏感的均值差；同时给出归一化相关供参考
        ma, mb = float(ai2.mean()), float(aj2.mean())
        photo = abs(ma - mb) / (abs(ma) + abs(mb) + EPS)
        ok = bool(geom <= float(max_shift) and photo <= float(max_photometric) and peak > 0.02)
        out.append({
            "i": int(i), "j": int(j), "dy": float(dy), "dx": float(dx),
            "residual": [float(dy), float(dx)], "geom_residual": geom,
            "peak": float(peak), "photometric": float(photo), "ok": ok,
        })

    if not out:
        return {"ok": True, "pairs": [], "failing": [], "max_residual": 0.0,
                "mean_photometric": 0.0, "num_pairs": 0, "scale": scale}
    failing = [p for p in out if not p["ok"]]
    return {
        "ok": len(failing) == 0,
        "pairs": out,
        "failing": failing,
        "max_residual": float(max(p["geom_residual"] for p in out)),
        "mean_photometric": float(np.mean([p["photometric"] for p in out])),
        "num_pairs": len(out),
        "scale": scale,
    }


# ---------------------------------------------------------------------------
# 7. 顶层管道
# ---------------------------------------------------------------------------

def _fourier_shift(img, sy, sx):
    """Fourier 域亚像素平移（循环）：``out(y,x) = img(y-sy, x-sx)``。"""
    a = np.asarray(img, dtype=np.float64)
    h, w = a.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    phase = np.exp(-2j * np.pi * (fy * sy + fx * sx))
    return np.real(np.fft.ifft2(np.fft.fft2(a) * phase))


def _synth_sample(full_h, full_w, rng):
    """合成样本：随机细胞状斑点 + 细纹理，跨视野非周期，便于配准。"""
    img = 0.45 + 0.03 * rng.standard_normal((full_h, full_w))
    n_spots = max(4, int(full_h * full_w / 260))
    ys = rng.integers(0, full_h, n_spots)
    xs = rng.integers(0, full_w, n_spots)
    ry = rng.uniform(1.5, 4.0, n_spots)
    rx = rng.uniform(1.5, 4.0, n_spots)
    amp = rng.uniform(0.15, 0.45, n_spots)
    yy = np.arange(full_h)[:, None]
    xx = np.arange(full_w)[None, :]
    for cy, cx, a, b, k in zip(ys, xs, ry, rx, amp):
        img += k * np.exp(-0.5 * (((yy - cy) / a) ** 2 + ((xx - cx) / b) ** 2))
    # 细胞边界样细纹
    img += 0.08 * np.sin(yy / 1.7) * np.cos(xx / 2.1)
    return img


def _synth_scan(cfg):
    rows = int(cfg.get("rows", 3))
    cols = int(cfg.get("cols", 3))
    h = int(cfg.get("tile_h", 64))
    w = int(cfg.get("tile_w", 64))
    overlap = float(cfg.get("overlap", 0.25))
    seed = int(cfg.get("seed", 0))
    rng = np.random.default_rng(seed)

    step_y = int(round(h * (1 - overlap)))
    step_x = int(round(w * (1 - overlap)))
    full_h, full_w = (rows - 1) * step_y + h, (cols - 1) * step_x + w
    sample = _synth_sample(full_h, full_w, rng)

    # 光路固定的照明不均：在像面（视野）坐标上，对所有视野相同
    yy = np.mgrid[0:h, 0:w][0].astype(np.float64)
    xx = np.mgrid[0:h, 0:w][1].astype(np.float64)
    illum = 0.70 + 0.42 * xx / max(w - 1, 1) + 0.18 * yy / max(h - 1, 1)
    illum *= 1.0 - 0.22 * (((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
                           / (0.5 * (w ** 2 + h ** 2)))

    n = rows * cols
    drift_rate = float(cfg.get("drift_rate", 2.5))
    drift = np.stack([np.linspace(0, drift_rate, n),
                      np.linspace(0, 0.7 * drift_rate, n)], axis=1)

    tiles = np.empty((n, h, w), dtype=np.float64)
    positions = np.empty((n, 2), dtype=np.float64)
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            oy, ox = r * step_y, c * step_x
            positions[i] = (oy, ox)
            # 只平移样本内容，照明固定在像面
            content = _fourier_shift(sample[oy:oy + h, ox:ox + w], drift[i, 0], drift[i, 1])
            tiles[i] = content * illum + 0.012 * rng.standard_normal((h, w))

    return {
        "tiles": tiles,
        "positions": positions,
        "times": np.arange(n, dtype=np.float64) * float(cfg.get("frame_period", 1.0)),
        "drift_truth": drift,
        "config": cfg,
    }


def load_microscope(source=None, config=None):
    """载入扫描数据；无输入时生成确定性合成扫描。

    ``source`` 可为 ``None``、``dict``、``.npz`` 路径或图像数组。合成数据含
    共享照明不均、随机细胞状样本、逐帧热漂移与噪声；返回 ``tiles``、名义
    ``positions``（像素）、``times``、``drift_truth`` 等。
    """
    cfg = dict(config or {})
    if isinstance(source, dict):
        return dict(source)
    if isinstance(source, str) and source.endswith(".npz"):
        with np.load(source, allow_pickle=False) as f:
            return {k: f[k] for k in f.files}
    arr = _try_array(source) if source is not None else None
    if arr is not None and arr.ndim >= 2 and arr.size >= 16:
        tiles = arr if arr.ndim >= 3 else arr[None]
        n, h, w = tiles.shape[0], tiles.shape[1], tiles.shape[2]
        per_row = int(np.ceil(np.sqrt(n)))
        positions = np.array(
            [[(i // per_row) * h * 0.85, (i % per_row) * w * 0.85] for i in range(n)],
            dtype=np.float64,
        )
        return {"tiles": tiles.astype(np.float64), "positions": positions,
                "times": np.arange(n, dtype=np.float64)}
    return _synth_scan(cfg)


def move_stage(state, positions=None, exposure_times=None, stage_speed=1.0):
    """载物台重新定位：曝光时刻对齐 → 更新位置。

    ``state`` 可为 state dict 或位置数组；返回带 ``exposure_positions`` 与
    ``alignment`` 的 dict。
    """
    if isinstance(state, dict):
        st = dict(state)
        pos = positions if positions is not None else st.get("positions")
        tt = st.get("times")
    else:
        st = {}
        pos = positions if positions is not None else state
        tt = None
    aligned = stage_timestamp_align(pos, t=tt, stage_speed=stage_speed,
                                    exposure_times=exposure_times)
    st["exposure_positions"] = aligned["positions"]
    st["alignment"] = aligned
    if "positions" in st:
        st["positions"] = aligned["positions"]
    return st


def _preprocess(state, config=None):
    """共享平场校正 + 灰度化，返回 (校正图, 灰度, 平场信息)。"""
    cfg = dict(config or {})
    tiles = np.asarray(state["tiles"], dtype=np.float64)
    if tiles.ndim == 2:
        tiles = tiles[None]
    flat_info = None
    if cfg.get("flatfield", True) and tiles.shape[0] >= 1:
        flat_info = shared_flatfield(tiles)
        flat = flat_info["flat"]
        if tiles.ndim == 4 and flat.ndim == 2:
            flat = flat[..., None]
        corrected = tiles / np.maximum(flat[None], EPS)
    else:
        corrected = tiles
    gray = np.stack([_as_gray(t) for t in corrected])
    return corrected, gray, flat_info


def stitch_tiles(state, config=None):
    """完整拼接：共享平场 → 漂移校正 → 多带融合 → 重叠校验。

    返回 ``image``、``drift``、``positions``（画布像素）、``checks``、``flat``。
    """
    cfg = dict(config or {})
    st = _coerce_state(state, cfg)
    tiles = np.asarray(st["tiles"], dtype=np.float64)
    if tiles.ndim == 2:
        tiles = tiles[None]
    n, h, w = tiles.shape[0], tiles.shape[1], tiles.shape[2]
    positions = st.get("positions")
    if positions is None:
        per_row = int(np.ceil(np.sqrt(n)))
        positions = np.array(
            [[(i // per_row) * h * (1 - float(cfg.get("overlap", 0.25))),
              (i % per_row) * w * (1 - float(cfg.get("overlap", 0.25)))]
             for i in range(n)], dtype=np.float64)
    positions = _coerce_pos(positions)

    corrected, gray, flat_info = _preprocess({"tiles": tiles}, cfg)
    drift_info = drift_online_estimate(
        {"tiles": corrected, "positions": positions},
        overlap_frac=float(cfg.get("overlap", 0.15)),
        smoothness=float(cfg.get("smoothness", 2.0)),
    )
    used_px = drift_info["corrected_pixels"]
    used_px = used_px - used_px.min(axis=0)

    checks = overlap_consistency_check(
        gray, positions=used_px,
        max_shift=float(cfg.get("max_shift", 8.0)),
        max_photometric=float(cfg.get("max_photometric", 0.05)),
        position_scale=1.0,
    )
    blended = seam_multiband_blend(
        corrected, positions=used_px, bands=int(cfg.get("bands", 4)),
    )
    return {
        "image": blended["image"],
        "canvas_shape": blended["canvas_shape"],
        "drift": drift_info["drift"],
        "positions": used_px,
        "alignment": stage_timestamp_align(positions, t=st.get("times")),
        "flat": flat_info,
        "checks": checks,
        "tiles": corrected,
        "scale": drift_info["scale"],
    }


def present_microscope(state, config=None):
    """输出展示用结果：8-bit 显示图、归一化浮点图与元数据。"""
    result = state if isinstance(state, dict) and "image" in state and "checks" in state \
        else stitch_tiles(state, config)
    img = np.asarray(result["image"], dtype=np.float64)
    lo, hi = float(img.min()), float(img.max())
    norm = (img - lo) / (hi - lo + EPS)
    return {
        "display": np.round(norm * 255.0).astype(np.uint8),
        "image": img,
        "normalized": norm,
        "shape": img.shape,
        "range": (lo, hi),
        "source": result,
    }


def _as_result(state, config):
    if isinstance(state, dict) and "image" in state and "checks" in state:
        return state
    return stitch_tiles(state, config)


def validate_microscope(state, config=None):
    """逐项校验拼接结果，返回 ``ok`` 与各项布尔/数值指标。"""
    cfg = dict(config or {})
    result = _as_result(state, cfg)
    checks = result["checks"]
    drift = np.asarray(result["drift"], dtype=np.float64)
    img = np.asarray(result["image"], dtype=np.float64)

    items = {
        "overlap_consistent": bool(checks["ok"]),
        "max_overlap_residual": float(checks["max_residual"]),
        "photometric_ok": bool(
            checks["mean_photometric"] <= float(cfg.get("max_photometric", 0.05))
        ),
        "drift_finite": bool(np.all(np.isfinite(drift))),
        "drift_anchored": bool(drift.size == 0 or np.allclose(drift[0], 0.0)),
        "image_nonempty": bool(img.size > 0),
        "no_nan": bool(np.all(np.isfinite(img))),
    }
    items["ok"] = bool(all(v for v in items.values() if isinstance(v, bool)))
    return items


def metrics_microscope(state, config=None):
    """量化指标：重叠残差、漂移幅度、亮度一致性、清晰度与对比度。"""
    result = _as_result(state, config)
    img = np.asarray(result["image"], dtype=np.float64)
    drift = np.asarray(result["drift"], dtype=np.float64)
    checks = result["checks"]
    g = _as_gray(img)
    low = _gauss_blur(g, 16.0)
    return {
        "num_tiles": int(np.asarray(result.get("tiles", [])).shape[0])
        if "tiles" in result else 0,
        "overlap_pairs": int(checks["num_pairs"]),
        "max_overlap_residual": float(checks["max_residual"]),
        "mean_photometric": float(checks["mean_photometric"]),
        "drift_max": float(np.max(np.abs(drift))) if drift.size else 0.0,
        "drift_end": drift[-1].tolist() if drift.size else [0.0, 0.0],
        "sharpness": float(np.mean(_sharpness_map(g))),
        "contrast": float(np.std(g)),
        "illumination_std": float(np.std(low)),
    }


def audit_microscope(state, config=None):
    """把校验与指标合并成一份可读审计结论。"""
    result = _as_result(state, config)
    report = validate_microscope(result, config)
    metrics = metrics_microscope(result, config)
    issues = [k for k, v in report.items() if isinstance(v, bool) and not v]
    return {
        "ok": bool(report["ok"]),
        "issues": issues,
        "report": report,
        "metrics": metrics,
        "summary": "pass" if report["ok"] else "fail: " + ", ".join(issues),
    }


def fallback_microscope(state, config=None):
    """降级路径：拼接失败时退回不做校正的直拼，保证总有可用输出。"""
    try:
        result = stitch_tiles(state, config)
        img = np.asarray(result["image"], dtype=np.float64)
        if img.size and np.all(np.isfinite(img)):
            return {"mode": "stitch", "image": img, "source": result}
        raise ValueError("invalid stitch output")
    except Exception as exc:  # noqa: BLE001 - 降级路径需要兜住所有异常
        tiles = np.asarray(_coerce_tiles(state, config), dtype=np.float64)
        if tiles.ndim == 2:
            tiles = tiles[None]
        n, h, w = tiles.shape[0], tiles.shape[1], tiles.shape[2]
        per_row = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / per_row))
        canvas = np.zeros((rows * h, per_row * w) + tiles.shape[3:], dtype=np.float64)
        for i in range(n):
            r, c = divmod(i, per_row)
            canvas[r * h:(r + 1) * h, c * w:(c + 1) * w] = tiles[i]
        return {"mode": "fallback", "image": canvas, "error": str(exc)}


def determinism_microscope(state, config=None, runs=2):
    """确定性检查：同一输入多次运行，输出应在 1e-12 内完全一致。"""
    runs = max(1, int(runs))
    outs = []
    for _ in range(runs):
        res = stitch_tiles(state, config)
        outs.append((np.asarray(res["image"], dtype=np.float64),
                     np.asarray(res["drift"], dtype=np.float64)))
    img0, drift0 = outs[0]
    img_ok = all(o[0].shape == img0.shape and np.allclose(o[0], img0, atol=1e-12)
                 for o in outs[1:])
    drift_ok = all(o[1].shape == drift0.shape and np.allclose(o[1], drift0, atol=1e-12)
                   for o in outs[1:])
    return {
        "deterministic": bool(img_ok and drift_ok),
        "image_stable": bool(img_ok),
        "drift_stable": bool(drift_ok),
        "runs": runs,
        "checksum": float(np.sum(img0)) if img0.size else 0.0,
    }
