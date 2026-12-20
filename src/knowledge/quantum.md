lede: Track A 需要的量子背景：为什么量子算法的大部分是“经典可逆电路”，Toffoli 为什么贵，什么是 reaction depth，以及纠错解码在做什么。不需要量子力学基础。
# 量子编译与纠错：工程师需要知道的部分

## 问题在哪

FeMoCo 这类量子化学问题的资源估算里，绝大多数门是在做经典算术（加法、比较、查表），只是必须用**可逆**的方式做。容错硬件上，Clifford 门（X、CX、CZ、H）几乎免费，Toffoli 要消耗“魔术态”，是成本的主体。

| 事实 | 后果 |
|---|---|
| 量子线路必须可逆 | 不能“丢掉”中间结果，算完要反向计算把辅助比特还原（uncompute） |
| 辅助比特没还原，会和结果纠缠 | 经典上输出看似正确，量子上干涉被破坏——验证器必须检查辅助比特 |
| Toffoli 需要魔术态和测量反馈 | Toffoli 数决定成本，测量反馈链决定运行时间（reaction depth） |
| 物理比特会出错 | 需要纠错码；每轮的 syndrome 必须在几微秒内解码 |

### 解决办法一：在经典输入上验证（A1）

对 Toffoli 线路，只要在所有（或抽样的）经典输入上检查输出、输入寄存器、辅助比特，就能发现绝大多数编译错误。位切片让一次按位运算同时模拟一批输入。

::: flow 编译器的三层验证（vqcc / 比赛评测的共同结构）
cfg cw=240 rh=100 nw=165
n sim 0 0 "位切片模拟" "一批输入并行" k=acc
n spec 0 1 "经典参考模型" "spec(x)" k=dark
n cmp 1 0 "逐位比对" "输出 / 输入 / 辅助" k=warn
n ce 2 0 "反例" "加回筛选集" k=todo
n off 1 1 "官方验证器" "最后一道关" k=pass
e sim -> cmp
e spec -> cmp
e cmp -> ce "失败"
e cmp -> off "通过"
cap: 本地验证要比官方验证器快几个数量级，才能放进搜索循环里。A1 的 `verify` 和 `equivalent` 就是这一层。
:::

::: callout analogy 借来的草稿纸
可逆计算像借了别人的草稿纸：可以在上面写中间结果，但还回去之前必须擦干净（uncompute）。如果没擦，下一个人（后续的量子干涉）会被你的草稿干扰——哪怕你的答案本身是对的。
:::

## 帧追踪与 reaction depth（A2）

容错计算里，很多修正不立刻执行，而是记在“帧”里：X 帧、Z 帧表示这个比特上有一个待处理的翻转。Clifford 门只是把帧从一个比特搬到另一个比特（经典处理器顺手就做了），Toffoli 和测量则必须等相关的帧确定之后才能继续。reaction depth = 最长的等待链。kickmix 用三个数组（x、z、经典比特）流式地算出它，状态大小与线路长度无关。

## 纠错解码（A3）

纠错码周期性地测量校验（syndrome），解码器把 syndrome 翻译成修正。最常用的是最小权完美匹配：把“缺陷”两两配对或连到边界，总权最小。在一维重复码上它是一个动态规划；在二维表面码上需要 blossom 算法。PyMatching 是开源的标准实现，Riverlane 把它做成实时硬件。

::: flow 一轮纠错
cfg cw=200 rh=96 nw=160
n q 0 0 "数据比特" "可能出错" k=dark
n s 1 0 "测量校验" "syndrome" k=acc
n d 2 0 "解码器" "MWPM，微秒级" k=warn
n c 3 0 "修正 / 更新帧" "不一定真的翻转" k=pass
e q -> s
e s -> d
e d -> c
e c:b -> q:b dash
cap: 解码慢于 syndrome 产生的速度时会积压（backlog），逻辑错误率随之恶化——这是实时解码的核心约束。
:::

## 和练习题的对应关系

| 题目 | 复刻了什么 | 源码 |
|---|---|---|
| A1 | 位切片模拟、转置、随机验证 | [[qualtran:kickmix/src/kickmix/sim/sim.h@inplace_transpose_64x64|inplace_transpose_64x64]]、[[qualtran:kickmix/src/kickmix/sim/fuzzer.h@CircuitFuzzer|CircuitFuzzer]] |
| A2 | x/z/c 三个深度数组的流式更新 | [[qualtran:kickmix/src/kickmix/circuit/circuit_util.cc@compute_reaction_depth|compute_reaction_depth]] |
| A3 | 带边界的最小权匹配 | [[pymatching:src/pymatching/matching.py@Matching.add_boundary_edge|add_boundary_edge]]、[[pymatching:src/pymatching/matching.py@Matching.decode|decode]] |
