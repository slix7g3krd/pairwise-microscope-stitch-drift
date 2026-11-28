# pairwise-microscope-stitch-drift

## 领域

游戏、图形与多媒体

## 主题

显微视野拼接与载物台漂移

## 说明

位置时间戳对齐、自适应聚焦层、共享平场。

初始状态下 `imaging/microscope.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
