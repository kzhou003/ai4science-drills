lede: 用三个 O(比特数) 的数组边读边算线路的“必须串行等待”深度，并在同一遍里数出 Toffoli——对应 Qualtran issue #1993：别为了算一个数把整条线路物化进内存。
# A2 · 流式 reaction depth 与 Toffoli 计数

## 题面速览

- **在系统中的位置**：容错量子计算里，Toffoli 和测量反馈决定线路的墙钟时间下限。kickmix 的 [[qualtran:kickmix/src/kickmix/circuit/circuit_util.cc@compute_reaction_depth|compute_reaction_depth]] 用 `x_depth`、`z_depth`、`c_depth` 三个数组跟踪；但 [[qualtran:kickmix/src/kickmix/circuit/circuit.cc#L756-L762|Circuit::reaction_depth]] 先把所有 op 拷进一个 vector 再算，issue #1993 报告大线路因此多占几 GB。
- **你要实现**：`reaction_depth(ops, nq, nb)` 和 `cost_summary(ops, nq, nb)`。`Op` 和 `parse` 已经给出。
- **难点在这几条规则**：
  1. Clifford 门（X、Z、CX、CZ）只传播深度，不加层；Toffoli（CCX、CCZ）和测量 +1。
  2. 条件门要把条件比特的 `c_depth` 也算进去。
  3. 无条件的 HMR / R 会把比特的深度清零；有条件时只能取 max。
  4. 只能遍历一次：输入可能是生成器。

**验收要点**：空线路 / 纯 Clifford 为 0 · 单个 Toffoli 或测量为 1 · 条件 Clifford 不加层 · X 反馈不串联、Z 反馈串联 · 共享目标的 Toffoli 并行 · 读前一个目标的 Toffoli 串联 · 重复模式不增长 · kickmix 自带的 5 层例子 · 复位的清零规则 · 未知门报错 · 生成器只遍历一次 · 20 万条 op 流式处理。

## 直觉与类比

::: callout analogy 装修队的工序表
X 帧、Z 帧像“这面墙刷没刷底漆”的记录：搬家具（Clifford 门）只是把记录从一面墙抄到另一面，不耽误工期；但贴墙纸（Toffoli）必须等底漆的结果出来才能决定怎么贴，所以工期 +1。测量像“验收”：验收结论晚于最后一次刷漆一层。整个项目的工期 = 所有墙上记录的最大值。你不需要保存每一道工序的流水账，只要每面墙的当前记录。
:::

## 图解：三个数组如何被一条 CCX 更新

::: flow CCX a b t 的读写关系
cfg cw=250 rh=80 nw=165
n xa 1 0 "x[a]" "控制位的 X 帧" k=acc
n xt 2 0.75 "x[t] = max(…)+1" "d, x[a], x[b]" k=warn
n xb 2 2 "x[b]" "控制位的 X 帧" k=acc
n za 1 2.75 "z[a] = max(…)+1" "d, z[t], x[b]" k=warn
n zt 0 2 "z[t]" "目标位的 Z 帧" k=vio
n zb 0 0.75 "z[b] = max(…)+1" "d, z[t], x[a]" k=warn
e xa -> xt
e xb -> xt
e xb -> za
e zt -> za
e zt -> zb
e xa -> zb
cap: d 是条件比特的深度（无条件为 0）。每条更新读的都是“别的比特”的旧值，所以按行原地写不会互相干扰。完整规则见 [[qualtran:kickmix/src/kickmix/circuit/circuit_util.cc#L118-L130|circuit_util.cc L118–L130]]。
:::

## 逐步演示

::: steps CCX q0 q1 q2 → CCX q2 q3 q4 → CCX q0 q1 q2
::: flow
cfg cw=210 rh=84 nw=150
n g1 0 0 "CCX q0 q1 q2" "第 1 个" k=acc
n g2 1 0 "CCX q2 q3 q4" "读 q2 的 X 帧" k=warn
n g3 2 0 "CCX q0 q1 q2" "再来一次" k=acc
e g1 -> g2
e g2 -> g3
:::
--- step 第 1 个 CCX {hl=g1}
x = `[0, 0, 1, 0, 0]`，z = `[1, 1, 0, 0, 0]`：目标 q2 的 X 帧在第 1 层可知，两个控制位的 Z 帧也是第 1 层。
--- step 第 2 个 CCX：q2 是控制位 {hl=g1,g2}
它要先知道 q2 的 X 帧（第 1 层），所以目标 q4 的 x 变成 2，控制位 q3 的 z 变成 2：x = `[0, 0, 1, 0, 2]`，z = `[1, 1, 1, 2, 0]`。
--- step 第 3 个 CCX：重复第 1 个 {hl=g2,g3}
z[q2] = 1，所以 q0、q1 的 z 变成 z[q2] + 1 = 2；x[q2] 保持 1。z = `[2, 2, 1, 2, 0]`。最大值仍是 2：`cost_summary` 返回 `{'toffolis': 3, 'reaction_depth': 2}`。
:::

## 易错点

- **Clifford 门也加一层。** X/CX 只是帧传播，经典控制器顺手就做了。`test_empty_and_clifford_only_circuits_have_depth_zero` 会抓到。
- **条件门忘了 `d`。** `HMR q0 b0` 后 `Z q1 if b0` 必须让 z[q1] ≥ 1，否则 `test_z_feedforward_before_x_basis_measurement_chains` 得到 1 而不是 2。
- **有条件的复位也清零。** 条件可能不成立，只能取 max。复位测试的第二个例子会抓到。
- **先 `list(ops)` 再遍历两次**（一次数 Toffoli、一次算深度）。生成器第二次是空的，Toffoli 数会对但深度变 0，或者反过来。
- **结果只取 x 和 z 的最大值**，漏了 c：单独一个 `HMR q0 b0` 的深度在 c 里。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
ops = parse("CCX q0 q1 q2\nCCX q2 q3 q4\nCCX q0 q1 q2")
reaction_depth(ops, 5, 0)          # 2
cost_summary(iter(ops), 5, 0)      # {'toffolis': 3, 'reaction_depth': 2}
reaction_depth(parse("HMR q0 b0\nZ q1 if b0\nHMR q1 b1\nX q2 if b1"), 3, 2)   # 2
```

#### 关键问题

1. 为什么 `X q1 if b0` 之后再测 q1（HMR）不会让深度变成 2，而 `Z q1 if b0` 会？
2. 状态需要多少内存？它和线路长度有关吗？
3. 两个 Toffoli 共享同一个目标位时，为什么可以并行（深度 1）？
4. 怎样在一次遍历里得到两个指标？
:::

::: hint 2 思路与常见坑
- 状态：`x = [0]*nq`、`z = [0]*nq`、`c = [0]*nb`。
- 每个 op：`d = c[op.cond] if op.cond is not None else 0`，再按模块 docstring 里的表更新。
- HMR 无条件：`c[b] = z[q] + 1; x[q] = z[q] = 0`。
- 结果：`max([0, *x, *z, *c])`。
- `cost_summary`：同一个 for 循环里 `if op.kind in ("CCX", "CCZ"): toffolis += 1`，再调用同一个更新函数。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. HMR 是 X 基测量，结果只受 Z 帧影响。`X q1 if b0` 只更新 x[q1]，测量不读它；`Z q1 if b0` 让 z[q1] = 1，测量结果要等到第 2 层。
2. O(量子比特数 + 经典比特数)，和线路长度无关。这就是 #1993 的要点：物化 op 列表每条约 135–170 字节，上亿条 op 就是十几 GB，而状态只有几 KB。
3. 第二个 Toffoli 只读两个控制位的 X 帧（都是 0）。它对目标位 q2 的 X 帧取 max，不需要等第一个 Toffoli 的结果——两次修正可以合并。
4. 把所有指标的更新放进同一个循环；需要更多指标（比特数峰值、按类型计数）时也一样。
:::
:::

## 参考解

::: solution solutions/a2_reaction_depth.py
{{code: solutions/a2_reaction_depth.py}}
:::

## 面试官追问 & 对照源码

- kickmix 还支持 `PUSH_CONDITION` / `POP_CONDITION`：一段代码整体受某个条件控制。用一个栈保存条件深度，怎么改你的代码？对照 [[qualtran:kickmix/src/kickmix/circuit/circuit_util.cc#L182-L188|circuit_util.cc L182–L188]]。
- 无条件 SWAP 在 kickmix 里直接交换两个比特的深度，有条件时则互相取 max：[[qualtran:kickmix/src/kickmix/circuit/circuit_util.cc#L80-L95|L80–L95]]。为什么条件 SWAP 不能直接交换？
- 本题期望值全部来自 kickmix 自己的测试：[[qualtran:kickmix/src/kickmix/circuit/circuit.test.cc#L172-L300|circuit.test.cc]]。如果要给 #1993 提 PR，你会怎么写一个“内存不随线路长度增长”的回归测试？
- 比赛评分看 Toffoli 数和比特数；reaction depth 决定运行时间。三者之间有哪些取舍（例如用更多辅助比特换更浅的深度）？
