# pairwise-rts-formation-path

## 领域

游戏、图形与多媒体

## 主题

RTS 编队框选与异步寻路

## 说明

屏幕空间框选快照、寻路结果代际校验、编队槽位稳定分配。

初始状态下 `game/rts_formation.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
