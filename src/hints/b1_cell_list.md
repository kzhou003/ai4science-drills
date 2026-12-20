lede: 原子势模型每一步都要先把原子图建出来。把盒子切成边长不小于 cutoff 的格子，每个原子只看相邻 27 个格子，O(N²) 变成 O(N)——但周期边界和“格子太少时的重复”是两个经典的坑。
# B1 · 周期边界的 linked-cell 邻居表（多体系 batch）

## 题面速览

- **在系统中的位置**：UMA、MACE、Orb 等原子势的输入是“cutoff 半径内的邻居对”。TorchSim 的 [[torchsim:torch_sim/neighbors/torch_nl.py@torch_nl_linked_cell|torch_nl_linked_cell]] 是推荐的纯 PyTorch 实现，[[torchsim:torch_sim/neighbors/torch_nl.py@torch_nl_n2|torch_nl_n2]] 是 O(N²) 的对照。MD 每步都要重建，所以它常常是推理之外最大的开销。
- **你要实现**：`cell_list_pairs(positions, system_idx, box, cutoff) -> (pairs, n_checks)`。`brute_force_pairs` 和 `_min_image` 已经给出。
- **难点在这几条规则**：
  1. 坐标可能在盒子外：建格子时要 wrap，但返回的 shift 要对**原始坐标**有效。
  2. 格子数 `nc = floor(L / cutoff)`；nc = 2 时 −1 和 +1 是同一个格子，必须去重。
  3. 不同体系的原子永远不是邻居。
  4. `box < 2·cutoff` 时最小像有歧义，直接报错。

**验收要点**：跨周期边界的邻居与 shift · cutoff 严格小于 · 未 wrap 坐标的 shift · 不跨体系 · 盒子太小报错 · nc = 2 不重复 · cutoff 恰为半个盒子 · 三个体系打乱顺序后与暴力一致 · 400 个原子时距离计算次数不到 N² 的十分之一。

## 直觉与类比

::: callout analogy 在小区里找邻居
要找“步行 5 分钟内的人”，不必挨家挨户问全城：把城市划成 5 分钟见方的街区，每个人只需要问自己街区和周围 8 个（三维是 26 个）街区。城市是环形的（周期边界）：最东边的街区和最西边的相邻。如果城市只有 2 个街区宽，“东边的邻居街区”和“西边的邻居街区”是同一个——别去问两遍。
:::

## 图解：一次查询的流程

::: flow linked-cell 邻居搜索
cfg cw=190 rh=96 nw=160
n grp 0 0 "按体系分组" "system_idx" k=dark
n wrap 1 0 "wrap 到盒内" "x mod L" k=acc
n cell 2 0 "分配格子" "nc = L // rc" k=acc
n nb 3 0 "27 个邻格去重" "集合" k=warn
n dist 4 0 "最小像距离" "< cutoff 才保留" k=pass
n out 4 1 "排序输出" "(i, j, shift)" k=pass
e grp -> wrap
e wrap -> cell
e cell -> nb
e nb -> dist
e dist -> out
cap: 距离和 shift 都用原始坐标计算，只有“分配格子”用 wrap 后的坐标。TorchSim 的 docstring 特别说明：返回的 `shifts_idx` 对**未 wrap** 的输入坐标有效（[[torchsim:torch_sim/neighbors/torch_nl.py@torch_nl_n2|torch_nl_n2]]）。
:::

## 逐步演示

::: steps L = 10、cutoff = 1，四个原子
::: flow
cfg cw=230 rh=84 nw=150
n a0 0 0 "原子 0" "x = 0.2" k=acc
n a1 1 0 "原子 1" "x = 9.9" k=acc
n a2 0 1 "原子 2" "(5.0, 5.0)" k=teal
n a3 1 1 "原子 3" "(5.6, 5.3)" k=teal
e a0 -> a1 "跨边界"
e a2 -> a3
:::
--- step 分格子 {hl=a0,a1,a2,a3}
nc = 10 // 1 = 10，格子边长 1。原子 0 在格子 x=0，原子 1 在格子 x=9：模 10 之后它们是相邻格子。
--- step 跨边界的一对 {hl=a0,a1}
d = 9.9 − 0.2 = 9.7，shift = −round(9.7/10) = −1，最小像位移 = −0.3，距离 0.3 < 1：输出 `(0, 1, (-1, 0, 0))` 和 `(1, 0, (1, 0, 0))`。
--- step 盒子中间的一对 {hl=a2,a3}
距离 √(0.36 + 0.09) ≈ 0.67 < 1，shift 为 0：`(2, 3, (0, 0, 0))` 和 `(3, 2, (0, 0, 0))`。
--- step 统计 {hl=a0,a1,a2,a3}
一共 4 个有序对，`n_checks = 4`：四个原子分在两对相邻格子里，只做了 4 次距离计算。400 个原子、L = 40、cutoff = 3 时，cell list 只算了 1,854 次，而暴力要算 159,600 次。
:::

## 易错点

- **格子坐标用原始坐标算。** 盒外的原子会落到不存在的格子里。
- **shift 用 wrap 后的坐标算。** 对盒外原子给出错误的 shift，`test_shift_is_valid_for_unwrapped_positions` 会抓到。
- **邻格不去重。** nc = 2 时每对原子被找到两次，`test_two_cells_per_dimension_does_not_double_count` 会抓到。
- **`int(x / size)` 在 x 恰好接近 L 时得到 nc。** 要截到 `nc − 1`。
- **用 `<=` cutoff。** 规则是严格小于。
- **把所有体系放进同一套格子。** 不同体系的原子会被配对。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
pos = [(0.2, 5.0, 5.0), (9.9, 5.0, 5.0), (5.0, 5.0, 5.0), (5.6, 5.3, 5.0)]
cell_list_pairs(pos, [0, 0, 0, 0], [10.0], 1.0)
# ([(0, 1, (-1, 0, 0)), (1, 0, (1, 0, 0)), (2, 3, (0, 0, 0)), (3, 2, (0, 0, 0))], 4)
```

#### 关键问题

1. 为什么格子边长必须不小于 cutoff？
2. 为什么要求 L ≥ 2·cutoff？
3. nc = 2 时，一个格子有几个不同的邻格（含自己）？
4. GPU 实现为什么常常不用“分组”，而是用 `system_idx` 做掩码？
:::

::: hint 2 思路与常见坑
- `by_system = defaultdict(list)` 按体系收集原子下标。
- 每个体系：`nc = max(1, int(L // cutoff))`，`size = L / nc`；`cell_of(p) = tuple(min(int((p[k] % L) / size), nc - 1) for k in range(3))`。
- `cells = defaultdict(list)`；对每个格子 c，邻格集合 `{((c[0]+dx)%nc, (c[1]+dy)%nc, (c[2]+dz)%nc)}`。
- 对每个 (i, j)，i ≠ j：`n_checks += 1`，用 `_min_image(positions[i], positions[j], L)` 求位移和 shift，长度 < cutoff 就记录。
- 最后 `sorted(pairs)`。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 距离 < cutoff 的两个原子，所在格子在每个维度上最多相差 1。格子更小就得看更远的格子（5×5×5 等），否则会漏。
2. 只有这样，每对原子至多一个像落在 cutoff 内，“最小像”唯一。更小的盒子需要枚举多个像（真实代码支持，本题不要求）。
3. 每个维度上 {c−1, c, c+1} 模 2 只有 2 个不同值，所以是 2³ = 8 个，不是 27 个。
4. GPU 上按体系循环会产生大量小 kernel（和 B2 是同一个问题）；把所有原子放进一个大张量、用掩码排除跨体系的对，可以一次 launch 处理整个 batch。
:::
:::

## 参考解

::: solution solutions/b1_cell_list.py
{{code: solutions/b1_cell_list.py}}
:::

## 面试官追问 & 对照源码

- TorchSim 的 linked-cell 实现见 [[torchsim:torch_sim/transforms.py@build_linked_cell_neighborhood|build_linked_cell_neighborhood]]。它怎么处理非正交（三斜）晶胞？你的 `L // cutoff` 应该换成什么？
- MD 里原子每步只移动一点点。Verlet list（cutoff + skin，几十步才重建一次）怎么减少重建次数？什么时候必须重建？
- 分子体系（非周期）和晶体（周期）混在一个 batch 里时，pbc 标志应该怎么传？TorchSim 的接口接受 `pbc: [n_systems, 3]`。
- 邻居数决定了模型的显存（边数 ∝ N × 密度），这正是 B3 里 `n_atoms_x_density` 这个显存指标的来历。
