lede: fairchem issue #2305：UMA 的 MoLE 层对 batch 里每个体系发一次小 matmul，64 个体系时 A100 被 CPU 发 kernel 的速度卡住，比 A2000 还慢。把行数相近的体系分组、每组一次 bmm，就是修复方案。
# B2 · MoLE 线性层：从逐体系循环到分组批量

## 题面速览

- **在系统中的位置**：UMA 的每个 MoLE 层（uma-s 有 27 层）用体系专属的权重 W_s = Σ_e C[s,e]·W[e]。[[fairchem:packages/fairchem-core/src/fairchem/core/models/uma/nn/mole.py@MOLE.forward|MOLE.forward]] 对每个体系调用一次 `linear_with_folded_batch`。issue #2305 实测：1 个体系时 74 次 `aten::mm`，64 个体系时 3,791 次。
- **你要实现**：`mole_loop`（含激活检查点切块）、`plan_groups`、`mole_grouped`。`LaunchCounter`、`mixed_weights` 已经给出。
- **难点在这几条规则**：
  1. 激活检查点会把输入切成片段，一个体系可能被切成两半：只算和片段有交集的部分。
  2. 分组：按行数降序扫描，加入后 `len × max ≤ max_pad × sum` 才放进当前组。
  3. 每组 padding 成 (组大小, 最大行数, in)，一次批量 matmul，再把有效行写回原位置。
  4. 行数为 0 的体系不发 launch。

**验收要点**：循环版与定义一致、每体系一次 launch · 片段跨体系 · 空体系 · 分组结果与 padding 上限 · 平局按下标 · max_pad = 1 只合并等长 · 分组版与循环版一致（含 bias）· 64 个体系时 launch 从 64 降到不超过 10。

## 直觉与类比

::: callout analogy 快递分拣：一件一车，还是按尺寸拼车
每个体系像一件包裹，matmul 像一趟车。原来是“一件包裹一趟车”：车（GPU）很快，但每趟都要排队拿派车单（CPU 发 kernel，约 4–8 µs），包裹一多，时间全花在派车上。拼车要按尺寸：大小差不多的包裹装一车（padding 少），差太多就另开一车（否则车厢大半是空的）。`max_pad` 就是“允许车厢空多少”。
:::

## 图解：两条路径

::: flow 循环版 vs 分组版
cfg cw=200 rh=96 nw=165
n x 0 0.5 "x：按体系排列" "sizes = [3,50,4,52,…]" k=dark
n loop 1 0 "逐体系 matmul" "7 次 launch" k=todo
n plan 1 1 "plan_groups" "降序 + padding 上限" k=acc
n pad 2 1 "padding + gather W_s" "(G, max, in)" k=acc
n bmm 3 1 "每组一次 bmm" "2 次 launch" k=pass
n y 3 0 "y：写回原位置" "结果一致" k=pass
e x -> loop
e x -> plan
e loop -> y
e plan -> pad
e pad -> bmm
e bmm -> y
cap: 循环版的 launch 数随体系数线性增长；分组版只随“尺寸种类”增长。代价是 padding 行上的无效计算，由 `max_pad` 控制。
:::

## 逐步演示

::: steps sizes = [3, 50, 4, 52, 7, 8, 0, 3]，max_pad = 2
::: flow
cfg cw=220 rh=84 nw=170
n s 0 0 "降序排列" "52,50,8,7,4,3,3" k=acc
n g1 1 0 "组 1" "体系 3,1,5,4" k=pass
n g2 2 0 "组 2" "体系 2,0,7" k=pass
e s -> g1
e g1 -> g2 "超限"
:::
--- step 排序 {hl=s}
跳过行数为 0 的体系 6，其余按行数降序：体系 3（52）、1（50）、5（8）、4（7）、2（4）、0（3）、7（3）。
--- step 组 1 {hl=g1}
52、50 → 2×52 = 104 ≤ 2×102；加 8 → 3×52 = 156 ≤ 2×110；加 7 → 4×52 = 208 ≤ 2×117 = 234。再加 4 → 5×52 = 260 > 2×121 = 242，超限，开新组。
--- step 组 2 {hl=g1,g2}
4、3、3 → 3×4 = 12 ≤ 2×10。最终 `[[3, 1, 5, 4], [2, 0, 7]]`：7 次 launch 变成 2 次。
--- step 64 个随机体系 {hl=g1,g2}
行数在 1–199 之间随机的 64 个体系，也只分成 2 组；padding 后的总行数是实际行数的 1.98 倍——launch 从 64 降到 2，代价是接近一倍的无效计算。GPU 上计算便宜、launch 贵时这很划算，反过来就不划算。
:::

## 易错点

- **片段起点不是 0。** 激活检查点切出的片段要用全局行号求交集，再减去 `start` 变成片段内下标。`test_loop_handles_an_activation_checkpoint_chunk_that_splits_systems` 会抓到。
- **空体系也发一次 launch。** 循环版和分组版都要跳过。
- **分组条件写成“相邻两个体系的比值”**，而不是整组的 padding 上限：分组结果不同，测试会抓到。
- **平局排序不稳定。** 行数相同按下标升序。
- **padding 行写回了结果。** 只能写回每个体系的前 `sizes[s]` 行。
- **bias 加了两次**（每组加一次再整体加一次）。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
plan_groups([3, 50, 4, 52, 7, 8, 0, 3])          # [[3, 1, 5, 4], [2, 0, 7]]
plan_groups([4, 4, 3, 3, 3], max_pad=1.0)        # [[0, 1], [2, 3, 4]]
c = LaunchCounter()
mole_loop(x[5:15], W, C, [10, 10, 15], c, start=5)
c.counts["mm"]                                    # 2
```

#### 关键问题

1. 为什么 A100 在这个负载上比 A2000 慢？
2. 循环版的 launch 数和什么成正比？分组版呢？
3. `max_pad` 调大、调小各有什么代价？
4. 为什么分组方案要按 `mole_sizes` 缓存？
:::

::: hint 2 思路与常见坑
- `mole_loop`：`Ws = mixed_weights(W, C)`；遍历体系区间 `[lo, hi)`，和 `[start, start+len(x))` 求交集，非空就 `out[a-start:b-start] = x[...] @ Ws[s].T` 并计一次 launch。
- `plan_groups`：`order = sorted(非空体系, key=lambda s: (-sizes[s], s))`；维护当前组的 `max`（第一个成员）和 `sum`。
- `mole_grouped`：`offsets = cumsum`；每组建零数组 `(G, m, in)`，填入各体系的行；`np.matmul(xs, Ws[group].transpose(0, 2, 1))`，计一次 launch；写回前 `sizes[s]` 行。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 每次前向的 kernel 数随体系数线性增长，每个 kernel 都很小，时间主要花在 CPU 发 kernel 上。issue 里 EPYC 主机每次 launch 约 7.9 µs，Threadripper 约 4.1 µs——瓶颈在 CPU 单核速度，GPU 再快也没用。
2. 循环版 ∝ 体系数 × 层数；分组版 ∝ 组数 × 层数，组数大致是“尺寸跨了多少个 2 倍”。
3. 调大：组更少、launch 更少，但 padding 行更多，无效 FLOPs 和显存增加。调小：padding 少，但组多。最优值取决于 launch 开销和单组计算量的比例。
4. 一个 batch 内 27 层的 `mole_sizes` 都相同；每层重新排序、算 gather 下标又会产生 CPU 开销（甚至小 kernel）。issue 里的 PR 把布局按 `mole_sizes` 和 chunk 缓存在 `MOLEGlobals` 上。
:::
:::

## 参考解

::: solution solutions/b2_mole_grouped.py
{{code: solutions/b2_mole_grouped.py}}
:::

## 面试官追问 & 对照源码

- fairchem 已有一个融合路径 [[fairchem:packages/fairchem-core/src/fairchem/core/models/uma/nn/mole.py@MOLEDGL|MOLEDGL]]，但依赖不在 PyPI 上的 `fairchem_cpp`。和“纯 PyTorch 分组 bmm”比，各有什么取舍？
- 只有一个体系时，[[fairchem:packages/fairchem-core/src/fairchem/core/models/uma/nn/mole.py@MOLE.merged_linear_layer|merged_linear_layer]] 可以把专家预先合并成一个普通 Linear。为什么多体系时不能这样做？
- 不 padding 的另一种做法是 grouped GEMM（每组不同 M），CUTLASS 和 Triton 都能做。它比“padding + bmm”好在哪里？
- CUDA Graph 也能消除 launch 开销。为什么在这里它不能直接解决问题？（提示：`mole_sizes` 每个 batch 都不同。）
