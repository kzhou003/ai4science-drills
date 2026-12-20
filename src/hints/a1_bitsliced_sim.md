lede: 用一个整数同时装下几十个输入样本，一条按位运算模拟所有样本；再在上面搭一个能报出“第一个反例”的验证器——这正是量子编译比赛评测器的核心。
# A1 · 位切片可逆线路模拟与等价验证

## 题面速览

- **在系统中的位置**：Google Quantum AI 的量子线路编译比赛要求提交的线路在经典输入上算对、辅助比特还原为 0。评测用 kickmix 的 [[qualtran:kickmix/src/kickmix/sim/sim.h@Sim|Sim]]，它一次模拟一个 64 位字那么多的样本；[[qualtran:kickmix/src/kickmix/sim/fuzzer.h@CircuitFuzzer|CircuitFuzzer]] 随机抽输入、比对期望输出。
- **你要实现**：`pack` / `unpack`（样本 ↔ 位切片）、`apply`（X、CX、CCX、SWAP）、`inverse`、`verify`、`equivalent`。`Counterexample` 已经给出。
- **难点在这几条规则**：
  1. `state[q]` 的第 k 位是第 k 个样本里比特 q 的值——这是一次转置。
  2. X 只能翻转低 `num_shots` 位，Python 的 `~` 会产生负数。
  3. 验证有三类错误：输出错、输入寄存器被改、辅助比特没还原；同一样本按这个顺序报第一个。
  4. 结果不能依赖 `batch_size`。

**验收要点**：pack 的位布局 · 往返一致 · X 不产生多余的位 · 非法门报错 · 三类反例各自被抓到 · 反例按输入顺序 · 同一样本的优先级 · 与 batch_size 无关 · 寄存器可放在任意物理比特 · 等价检查 · 300 门随机线路与逐样本模拟一致。

## 直觉与类比

::: callout analogy 一张考卷同时批 64 份
老师不是一份一份地批，而是把 64 份答卷叠在一起，在同一题的位置打一个孔：孔下面是对是错，64 份一起看。位切片就是这样：“同一题”= 同一个比特，“叠在一起”= 把 64 个样本的这个比特放进一个整数，“打孔”= 一条按位运算（`^`、`&`）。CCX 就是 `t ^= a & b`，一次处理全部样本，没有任何按样本的 if。
:::

## 图解：从样本到位切片，再到验证

::: flow 一次验证的数据流
cfg cw=190 rh=96 nw=160
n xs 0 0 "输入样本" "x = 0..7" k=dark
n pk 1 0 "pack 转置" "样本×比特→比特×样本" k=acc
n ap 2 0 "apply 线路" "整字按位运算" k=teal
n rd 3 0 "按寄存器读出" "unpack" k=acc
n ck 4 0 "三类检查" "输出/输入/辅助" k=warn
n ce 4 1 "Counterexample" "第一个失败样本" k=todo
e xs -> pk
e pk -> ap
e ap -> rd
e rd -> ck
e ck -> ce "失败"
cap: 关键是第二步：模拟时按“比特”取字，才能一条指令处理一批样本。kickmix 用 [[qualtran:kickmix/src/kickmix/sim/sim.h@inplace_transpose_64x64|inplace_transpose_64x64]] 做同样的转置。
:::

## 逐步演示

::: steps 线路 out = (a AND b) XOR c，3 个样本同时跑
::: flow
cfg cw=230 rh=90 nw=140
n a 0 0 "q0..q2 输入" "a,b,c" k=acc
n anc 1 1 "q4 辅助" "存 a AND b" k=warn
n out 2 0 "q3 输出" "结果" k=pass
e a -> anc "CCX"
e anc -> out "CX"
e a -> out "CX c"
:::
--- step pack 三个样本 {hl=a}
样本 x = 0b011、0b101、0b111（低位是 a）。`pack(xs, 5)` 得到 `state = [0b111, 0b101, 0b110, 0, 0]`：比如 q1（b）的字是 `0b101`，表示样本 0 和样本 2 的 b = 1。
--- step CCX q0 q1 q4 {hl=a,anc}
`state[4] ^= state[0] & state[1]` = `0b111 & 0b101` = `0b101`：样本 0、2 的 a AND b = 1。unpack 后三个样本的整数是 `[19, 5, 23]`。
--- step CX q4 q3 与 CX q2 q3 {hl=anc,out}
先把辅助比特拷到输出：q3 = `0b101`；再异或 c（q2 = `0b110`）：q3 = `0b011`。此时样本整数为 `[27, 13, 23]`。
--- step CCX q0 q1 q4（还原辅助比特） {hl=a,anc}
再做一次同样的 CCX，q4 回到 0。最终 `[11, 13, 7]`：输出位（第 3 位）分别是 1、1、0，等于 (a∧b)⊕c。漏掉这一步，`verify` 在 x = 3 处报 `Counterexample(3, 'dirty_ancilla', 1)`。
:::

## 易错点

- **用 `~` 实现 X。** Python 整数没有固定宽度，`~0b101` 是 `-6`，之后 unpack 读到一堆 1。测试 `test_x_flips_only_the_live_shots` 会抓到。
- **忘了检查辅助比特和输入寄存器。** 经典上看输出对了就行，但在量子线路里残留的垃圾会和结果纠缠，干涉就坏了。两个专门的测试分别抓这两类。
- **按批找到失败就返回批里“最小的 x”**，而不是按输入顺序的第一个。`inputs = [7, 5, 4]` 的测试会抓到。
- **同一样本先报 dirty_ancilla。** 优先级是 output → input → ancilla。
- **寄存器假定在 0..k-1 号比特上。** 测试把 a、b、c 放在 4、2、0 号比特。
- **inverse 原地反转了输入列表。** 调用方的线路被你改了，测试会发现。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
GOOD = [("CCX", 0, 1, 4), ("CX", 4, 3), ("CX", 2, 3), ("CCX", 0, 1, 4)]
spec = lambda x: ((x & 1) & ((x >> 1) & 1)) ^ ((x >> 2) & 1)
pack([0b011, 0b101, 0b111], 5)          # [0b111, 0b101, 0b110, 0, 0]
verify(GOOD, 5, [0, 1, 2], [3], [4], spec, range(8))        # None
verify(GOOD[:-1], 5, [0, 1, 2], [3], [4], spec, range(8))   # Counterexample(3, 'dirty_ancilla', 1)
```

#### 关键问题

1. 为什么 kickmix 要先转置，而不是直接对每个样本跑一遍线路？
2. X 门在位切片上应该和什么异或？
3. 验证一个批次时，怎么保证返回的是“按输入顺序”的第一个反例？
4. `equivalent` 为什么只需要一次正向和一次逆向模拟？
:::

::: hint 2 思路与常见坑
- `pack`：对每个样本 k、每个比特 q，若 `(x >> q) & 1` 就 `state[q] |= 1 << k`；`unpack` 反过来。
- `apply`：`ones = (1 << num_shots) - 1`；X 用 `^= ones`，CX `^= state[c]`，CCX `^= state[a] & state[b]`，SWAP 交换两个字。
- `verify`：按 `batch_size` 切输入 → 在“寄存器坐标”里 pack → 把每一位放到对应的物理比特 → apply → 分别读出输出、输入、辅助寄存器 → 在批内按样本顺序检查三类错误。
- `equivalent`：`state = pack(xs, n)`，apply ops1，再 apply `inverse(ops2)`，比较 unpack 结果和输入。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 逐样本模拟有大量分支和每样本一次的循环；转置后每个门只做一次整字运算，64 个样本（或 Python 里任意多个）同时完成。Stim、kickmix 的速度都来自这里，再叠加 SIMD（kickmix 有 128/256/512 位版本）。
2. 和“低 `num_shots` 位全 1”的掩码异或。C++ 里字宽固定，取反就行；Python 必须自己限定宽度。
3. 批是按输入顺序切的，批内也按样本顺序扫描，遇到第一个失败就返回，所以全局顺序得到保持。
4. 若 ops1 和 ops2 计算同一个可逆函数 f，则 `inverse(ops2) ∘ ops1 = f⁻¹ ∘ f = I`。不需要知道 f 是什么，这让它适合做编译器的回归检查：优化前后必须等价。代价是它只在给定的输入上成立。
:::
:::

## 参考解

::: solution solutions/a1_bitsliced_sim.py
{{code: solutions/a1_bitsliced_sim.py}}
:::

## 面试官追问 & 对照源码

- kickmix 的 `Sim` 是模板 `Sim<TWord, count_shots>`，字宽可以是 64/128/256/512 位：[[qualtran:kickmix/src/kickmix/sim/sim.h@Sim|sim.h]]。你的 Python 版本里“字宽”是什么？换成 numpy 的 `uint64` 数组需要改哪些地方？
- 比赛的验证器还要检查相位（线路在量子上等价，不只是经典置换）。经典位切片模拟能发现相位错误吗？kickmix 的 `OutputSample` 里有 `phase_half_turns` 字段：[[qualtran:kickmix/src/kickmix/sim/fuzzer.h@OutputSample|OutputSample]]。
- 抽样验证通过，不等于线路在全部 2ⁿ 个输入上都对。vqcc 的做法是“先在筛选集上验证，再在全域确认，把反例加回筛选集”。你会怎么把这个循环接到 `verify` 上？
- 测量与条件门（HMR、`X q if b`）怎么在位切片里表示？提示：经典比特也是一个字，条件门是“按位与掩码”。
