"""算法层面的验收测试：检查各机制是否真的解决了所述问题，
而不只是"返回非 None"（契约测试见 test_microscope.py）。"""

import numpy as np
import pytest

import imaging.microscope as m


# ---------------------------------------------------------------------------
# 合成数据与工具
# ---------------------------------------------------------------------------

def _pattern(h, w, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    img = 0.45 + 0.03 * rng.standard_normal((h, w))
    for _ in range(max(6, h * w // 140)):
        cy, cx = rng.uniform(0, h), rng.uniform(0, w)
        a, b = rng.uniform(1.2, 3.0, 2)
        img += rng.uniform(0.2, 0.5) * np.exp(-0.5 * (((yy - cy) / a) ** 2 + ((xx - cx) / b) ** 2))
    img += 0.06 * np.sin(yy / 1.8) * np.cos(xx / 2.2)
    return img


# ---------------------------------------------------------------------------
# 1. 位置时间戳对齐
# ---------------------------------------------------------------------------

def test_timestamp_align_beats_nearest_sample():
    t = np.arange(12) * 0.05                      # 50ms 采样
    velocity = np.array([40.0, 30.0])             # px/s
    pos = t[:, None] * velocity
    exp_t = t + 0.021                             # 曝光在采样间隔内偏移 21ms
    exp_t[-1] = t[-1]                             # 末点不外推（避免超出采样范围被截断）
    true_pos = exp_t[:, None] * velocity

    out = m.stage_timestamp_align(pos, t=t, exposure_times=exp_t)
    interp_err = np.max(np.abs(out["positions"][:-1] - true_pos[:-1]))
    nearest_err = np.max(np.abs(pos[:-1] - true_pos[:-1]))

    assert interp_err < nearest_err, "插值应优于取最近采样"
    assert interp_err < 0.5, "曝光时刻位置误差应在一像素内"
    assert out["sync_error"] > 0


def test_timestamp_align_reports_velocity():
    t = np.linspace(0, 1, 6)
    pos = np.column_stack([t * 10, t * -5])
    out = m.stage_timestamp_align(pos, t=t)
    assert np.allclose(out["velocity"][2], [10, -5], atol=1e-6)


# ---------------------------------------------------------------------------
# 2. 自适应聚焦层
# ---------------------------------------------------------------------------

def test_adaptive_focus_varies_across_field():
    stack = m._synth_zstack(z=6, h=48, w=48)
    out = m.adaptive_focus_layer(stack)
    left = out["index"][:, :24].mean()
    right = out["index"][:, 24:].mean()
    assert abs(left - right) > 0.8, "厚样本不同位置应选到不同焦面"
    # 自适应合成的图应比固定取中间层更清晰
    fixed = m._sharpness_map(stack[3]).mean()
    adaptive = m._sharpness_map(out["layer"]).mean()
    assert adaptive > fixed * 1.05


def test_adaptive_focus_matches_oracle():
    stack = m._synth_zstack(z=6, h=32, w=32)
    out = m.adaptive_focus_layer(stack)
    sharp = np.stack([m._sharpness_map(p) for p in stack])
    oracle = np.take_along_axis(sharp, np.argmax(sharp, axis=0)[None], axis=0)[0].mean()
    chosen = m._sharpness_map(out["layer"]).mean()
    assert chosen > 0.95 * oracle


# ---------------------------------------------------------------------------
# 3. 共享平场
# ---------------------------------------------------------------------------

def _true_illum(h, w):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    illum = 0.70 + 0.42 * xx / (w - 1) + 0.18 * yy / (h - 1)
    illum *= 1.0 - 0.22 * (((xx - w / 2) ** 2 + (yy - h / 2) ** 2)
                           / (0.5 * (w ** 2 + h ** 2)))
    return illum


def test_shared_flatfield_recovers_illumination_shape():
    st = m.load_microscope(config={"rows":4, "cols":4, "tile_h":64, "tile_w":64})
    truth = _true_illum(64, 64)
    est = m.shared_flatfield(st["tiles"])["flat"]
    ratio = est / truth
    ratio /= np.median(ratio)
    assert np.std(np.log(ratio)) < 0.05, "平场应恢复共享照明形状"


def test_shared_flatfield_removes_checkerboard():
    """重叠区亮度差：共享平场后应显著小于未校正，且接近逐视野平场。"""
    st = m.load_microscope(config={"rows":3, "cols":3, "tile_h":64, "tile_w":64,
                                   "overlap":0.3, "drift_rate":0.0})
    tiles = st["tiles"]
    h = w = 64
    illum = _true_illum(h, w)

    def photo_residual(field):
        cor = tiles / field
        diffs = []
        for i, j in ((0, 1), (0, 3), (0, 4), (1, 2), (4, 5)):
            delta = st["positions"][j] - st["positions"][i]
            p = m._overlap_patch(cor[i], cor[j], delta)
            if p is None:
                continue
            a, b = p
            diffs.append(abs(a.mean() - b.mean()) / (a.mean() + b.mean()))
        return float(np.mean(diffs))

    raw = photo_residual(np.ones((h, w)))
    shared = photo_residual(m.shared_flatfield(tiles)["flat"])
    assert shared < 0.5 * raw, "共享平场应显著压低重叠区亮度差"


# ---------------------------------------------------------------------------
# 4. 漂移在线估计
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rate", [0.5, 2.0, 4.0])
def test_drift_estimation_tracks_truth(rate):
    st = m.load_microscope(config={"rows":3, "cols":3, "tile_h":64, "tile_w":64,
                                   "drift_rate":rate})
    out = m.drift_online_estimate({"tiles": st["tiles"], "positions": st["positions"]})
    err = np.max(np.abs(out["drift"] - st["drift_truth"]))
    assert err < 0.5, f"漂移估计误差 {err:.2f}px 过大"
    assert np.allclose(out["drift"][0], 0.0), "首帧应锚定为零"


def test_drift_robust_to_local_corruption():
    rng = np.random.default_rng(7)
    st = m.load_microscope(config={"rows":3, "cols":3, "tile_h":64, "tile_w":64,
                                   "drift_rate":2.5})
    bad = st["tiles"].copy()
    bad[4] = rng.standard_normal(bad[4].shape) * 0.5 + 0.5   # 损坏一个视野
    out = m.drift_online_estimate({"tiles": bad, "positions": st["positions"]})
    # 其他视野的漂移不应被这个局部错位拉偏
    err = np.max(np.abs(np.delete(out["drift"], 4, axis=0)
                        - np.delete(st["drift_truth"], 4, axis=0)))
    assert err < 0.6, "局部损坏不应污染全局漂移"
    assert 4 in out["outliers"], "损坏视野应被标记为异常"


def test_drift_calibrates_stage_units():
    st = m.load_microscope(config={"rows":3, "cols":3, "tile_h":64, "tile_w":64})
    pos_px = st["positions"]
    pos_units = pos_px / 0.5                     # 1 单位 = 0.5 像素
    out = m.drift_online_estimate({"tiles": st["tiles"], "positions": pos_units})
    assert abs(out["scale"] - 0.5) < 0.03, "应自标定出位置单位→像素比例"
    # 像素坐标输入应保持 1.0
    out2 = m.drift_online_estimate({"tiles": st["tiles"], "positions": pos_px})
    assert abs(out2["scale"] - 1.0) < 1e-6


@pytest.mark.parametrize("unit_px", [0.25, 0.4, 0.5, 2.0])
def test_stitch_works_in_stage_units(unit_px):
    """位置以载物台步进给出时，整条拼接链也应通过（自标定闭环）。"""
    st = m.load_microscope(config={"rows":3, "cols":3, "tile_h":64, "tile_w":64,
                                   "overlap":0.25})
    st["positions"] = st["positions"] / unit_px
    result = m.stitch_tiles(st)
    assert result["checks"]["ok"], result["checks"]["failing"]
    assert result["checks"]["max_residual"] < 2.0


# ---------------------------------------------------------------------------
# 5. 接缝多带融合
# ---------------------------------------------------------------------------

def test_multiband_preserves_high_frequency_at_seam():
    h, w = 64, 64
    overlap = w // 2
    full = _pattern(h, w + overlap, seed=1)       # 总宽 = 单幅 + 重叠
    a = full[:, :w]
    b = m._fourier_shift(full[:, overlap: overlap + w], 0.0, 0.4)
    pos = np.array([[0.0, 0.0], [0.0, float(overlap)]])
    canvas_w = overlap + w

    out = m.seam_multiband_blend([a, b], positions=pos, bands=4)["image"]

    # 固定权重平均作对照
    hann = np.outer(np.hanning(h), np.hanning(w))
    acc = np.zeros((h, canvas_w))
    den = np.zeros((h, canvas_w))
    for img, p in ((a, pos[0]), (b, pos[1])):
        x0 = int(p[1])
        acc[:, x0:x0 + w] += img * hann
        den[:, x0:x0 + w] += hann
    naive = acc / np.maximum(den, 1e-9)

    # 重叠区在画布上为 [overlap, w)；真值内容就是 full 的这些列
    truth = full[:, overlap:w]

    def hf(img, sl=None):
        band = img - m._gauss_blur(img, 1.0, axes=(0, 1))
        return band if sl is None else band[:, sl]

    def ncc(x, y):
        x = (x - x.mean()) / (x.std() + 1e-9)
        y = (y - y.mean()) / (y.std() + 1e-9)
        return float(np.mean(x * y))

    ov = slice(overlap, w)
    gt = hf(truth)
    assert gt.size > 0
    # 多带融合的高频结构与真值相关度应高于固定权重平均（后者把错位纹理抹平/叠影）
    assert ncc(hf(out, ov), gt) > ncc(hf(naive, ov), gt) + 0.02
    # 且高频能量不应显著偏离真值（固定权重会因叠影明显偏大）
    assert abs(hf(out, ov).std() - gt.std()) < abs(hf(naive, ov).std() - gt.std())


def test_multiband_has_no_seam_step():
    h, w = 64, 64
    full = _pattern(h, 2 * w, seed=2)
    a, b = full[:, :w], full[:, w // 2: w // 2 + w]
    pos = np.array([[0.0, 0.0], [0.0, w / 2.0]])
    out = m.seam_multiband_blend([a, b], positions=pos)["image"]
    grad = np.abs(np.gradient(out, axis=1))
    seam = grad[:, w // 2 - 1].mean()
    overall = grad.mean()
    assert seam < 1.5 * overall, "接缝处梯度不应显著高于整体"


# ---------------------------------------------------------------------------
# 6. 重叠区一致性校验
# ---------------------------------------------------------------------------

def test_overlap_check_flags_bad_registration():
    st = m.load_microscope(config={"rows":3, "cols":3, "tile_h":64, "tile_w":64,
                                   "drift_rate":0.0})
    good = m.overlap_consistency_check(st["tiles"], positions=st["positions"])
    assert good["ok"] and good["max_residual"] < 1.0

    # 人为把某个视野挪偏 6px，应被检出
    pos_bad = st["positions"].copy()
    pos_bad[4] += np.array([6.0, 6.0])
    bad = m.overlap_consistency_check(st["tiles"], positions=pos_bad)
    assert not bad["ok"]
    assert bad["max_residual"] > 2.0


# ---------------------------------------------------------------------------
# 7. 端到端
# ---------------------------------------------------------------------------

def test_end_to_end_stitch_passes_all_checks():
    st = m.load_microscope(config={"rows":3, "cols":3, "tile_h":64, "tile_w":64,
                                   "drift_rate":3.0})
    result = m.stitch_tiles(st)
    report = m.validate_microscope(result)
    assert report["ok"], report
    assert np.max(np.abs(result["drift"] - st["drift_truth"])) < 0.5
    audit = m.audit_microscope(result)
    assert audit["ok"] and audit["issues"] == []


def test_determinism():
    st = m.load_microscope(config={"rows":2, "cols":2, "tile_h":40, "tile_w":40})
    out = m.determinism_microscope(st, runs=3)
    assert out["deterministic"]


def test_fallback_always_returns_image():
    out = m.fallback_microscope(np.ones((1, 10, 10)))
    assert out["image"].size > 0 and np.all(np.isfinite(out["image"]))
