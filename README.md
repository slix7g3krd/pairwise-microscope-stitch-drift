# pairwise-microscope-stitch-drift

## 领域

游戏、图形与多媒体

## 主题

显微视野拼接与载物台漂移

## 说明

位置时间戳对齐、自适应聚焦层、共享平场、漂移在线估计、接缝多带融合与重叠区
一致性校验。初始状态下 `imaging/microscope.py` 中所有函数抛出
`NotImplementedError`，测试全部失败；现已实现。

```bash
python -m pytest -q
```

`tests/test_microscope.py` 只检查入口契约（返回非 `None`）；
`tests/test_algorithms.py` 检查各机制是否真的解决所述问题（漂移误差、平场
形状恢复、接缝高频保留、异常视野检测等）。

## 实现要点

| 问题 | 做法 | 关键函数 |
| --- | --- | --- |
| 曝光时刻与位置采样不同步 | 对位置时间戳分段线性插值到曝光时刻，报告插值收益 | `stage_timestamp_align` |
| 每视野固定张数导致边缘失焦 | 逐像素清晰度图，沿 z 轴归一化后选峰 + 抛物线亚层插值 | `adaptive_focus_layer` |
| 逐视野独立平场产生棋盘格 | 逐像素低分位（压掉移动样本）后再低通，得到**共享**照明包络 | `shared_flatfield` |
| 热漂移 + 局部错位拉偏全局配准 | 相邻视野重叠区相位相关 → 稳健加权 + 二阶平滑最小二乘，低峰值对剔除 | `drift_online_estimate` |
| 固定权重融合抹平重复纹理 | 拉普拉斯金字塔多带融合，细频带按"谁更清晰"加权、粗频带平滑过渡 | `seam_multiband_blend` |
| 需要校验重叠区 | 校正后重叠区的残余几何偏移与光度差 | `overlap_consistency_check` |

### 关键约定

* 相位相关 `phase_correlate(ref, mov)` 返回 `(dy, dx, peak)`，满足
  `mov(y, x) ≈ ref(y - dy, x - dx)`。
* 位置 `pos` 以 `(y, x)` 给出，单位可以是像素或载物台步进；比例由重叠区
  相关残差自标定（像素输入保持 1.0）。
* 热漂移使内容相对名义位置平移 `drift`，因此画布左上角取 `nominal - drift`。

### 参考数值

以默认 3×3、64px 视野、25% 重叠的合成扫描为例：漂移估计误差 < 0.2px，
重叠区残余偏移 < 1px，共享平场校正后重叠区平均亮度差 < 1%（原始数据
~10%）。
