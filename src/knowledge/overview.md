lede: 这套题在练什么：AI4Science 公司真正需要 infra 工程师解决的四类问题，以及每道题对应的开源项目、比赛和公司岗位。
# 总览：AI4Science 里的系统工程

## 问题在哪

AI4Science 的模型本身常常不大，难的是把它放进一个“生成 → 验证 → 再训练”的循环里跑得又快又可靠。下面这张表是各条赛道里最常见的工程瓶颈：

| 事实 | 后果 | 对应的题 |
|---|---|---|
| 量子编译的正确性只能靠大量输入去验证 | 验证器的吞吐和反例质量决定迭代速度 | A1、A2 |
| 量子纠错每轮只有几微秒 | 解码器的延迟决定能不能实时纠错 | A3 |
| 原子势每个 MD 步都要建图、推理一次 | 小算子、小 kernel 太多，GPU 被 CPU 卡住 | B1、B2 |
| 几百个体系大小不一、收敛时间不一 | 批调度决定显存利用率和总耗时 | B3 |
| 结构模型的 pair 表示是 N×N | 显存随长度平方增长，长序列先 OOM | C1、C2 |
| 一次预测 = CPU 检索 + GPU 推理 | 两段耦合时 GPU 空转 | C3 |
| 后训练的奖励来自 Lean、模拟器、评测器 | 验证器的调度、缓存、超时策略直接影响训练信号 | D1 |
| 进化式搜索要在多样性和爬山之间平衡 | 程序库的设计决定能不能找到新解 | D2 |
| agent 评测要跑成千上万个沙箱 trial | 重试策略错了，分数就不可信 | D3 |

### 一个共同的结构：验证回路

::: flow 四个 track 在同一个循环里的位置
cfg cw=200 rh=100 nw=165
n gen 0 0 "生成候选" "LLM / 生成模型" k=acc
n sim 1 0 "预测 / 模拟" "原子势、结构模型" k=teal
n ver 2 0 "验证" "Lean、模拟器、实验" k=warn
n rew 3 0 "奖励 / 选择" "GRPO、MAP-Elites" k=pass
n tB 1 1 "Track B、C" "推理与调度" k=ghost
n tA 2 1 "Track A" "验证与代价分析" k=ghost
n tD 3 1 "Track D" "后训练与搜索" k=ghost
e gen -> sim
e sim -> ver
e ver -> rew
e rew:t -> gen:t dash
e tB -> sim dash
e tA -> ver dash
e tD -> rew dash
cap: 越靠左的环节越像“推理服务”，越靠右越像“后训练系统”。验证越快越便宜，RL 和搜索的杠杆就越大。
:::

::: callout analogy 一家只认实验结果的工厂
把 AI4Science 公司想成一家工厂：设计部门（生成模型）不停出图纸，质检（验证器）决定哪张图纸能进生产线，质检报告又反过来训练设计部门。工厂的产能往往不卡在设计，而卡在质检排队、仓库装不下（显存）、传送带空转（GPU 等 CPU）。这套题练的就是这些“工厂工程”。
:::

## 和公司、比赛、开源项目的对应

| Track | 对应公司 / 岗位 | 比赛 | 开源项目与入口 |
|---|---|---|---|
| A 量子编译与纠错 | Google Quantum AI、Riverlane、PsiQuantum | Google Quantum AI 量子线路编译（Kaggle） | Qualtran / kickmix（issue #1987、#1993）、Stim、PyMatching |
| B 原子势与批量模拟 | Periodic Labs、NVIDIA、CuspAI、Orbital | Matbench Discovery（常年榜单） | fairchem（#2305）、TorchSim（#644）、MACE |
| C 结构模型推理服务 | Isomorphic Labs、Chai、Boltz | CASP（两年一届） | OpenFold3（#421）、Boltz（#167）、cuEquivariance |
| D 验证器驱动的后训练与搜索 | Harmonic、Axiom、前沿实验室的科学团队 | PLE agent harness、Squares in Squares（Kaggle） | verl、OpenEvolve、Harbor |

## 建议顺序

1. 先做每个 track 的第一题（A1、B1、C1、D1），建立四个领域的基本概念。
2. 再按你的目标选主线：想去量子方向做 A2、A3；想去材料 / 模拟做 B2、B3；想去药物发现平台做 C2、C3；想去后训练 / agent 做 D2、D3。
3. 做完一道题，去读它“面试官追问 & 对照源码”里的真实代码，再看对应的 issue——这时你已经具备提 PR 的背景了。

## 和练习题的对应关系

| 题目 | 复刻了什么 | 源码 |
|---|---|---|
| A1 | kickmix 的位切片模拟与随机验证 | [[qualtran:kickmix/src/kickmix/sim/fuzzer.h@CircuitFuzzer|CircuitFuzzer]] |
| A2 | reaction depth 的帧深度传播 | [[qualtran:kickmix/src/kickmix/circuit/circuit_util.cc@compute_reaction_depth|compute_reaction_depth]] |
| A3 | 最小权匹配解码 | [[pymatching:src/pymatching/matching.py@Matching.decode|Matching.decode]] |
| B1 | linked-cell 邻居表 | [[torchsim:torch_sim/neighbors/torch_nl.py@torch_nl_linked_cell|torch_nl_linked_cell]] |
| B2 | MoLE 层的逐体系循环 | [[fairchem:packages/fairchem-core/src/fairchem/core/models/uma/nn/mole.py@MOLE.forward|MOLE.forward]] |
| B3 | 装箱与 in-flight 批调度 | [[torchsim:torch_sim/autobatching.py@InFlightAutoBatcher|InFlightAutoBatcher]] |
| C1 | 三角乘法分块与 chunk 调优 | [[openfold3:openfold3/core/utils/chunk_utils.py@ChunkSizeTuner|ChunkSizeTuner]] |
| C2 | OOM 处理与退出码 | [[boltz:src/boltz/data/write/writer.py@BoltzWriter|BoltzWriter]] |
| C3 | MSA 与推理的两段式运行 | [[openfold3:openfold3/run_openfold.py@align_msa_server|align_msa_server]] |
| D1 | GRPO 组内优势 | [[verl:verl/trainer/ppo/core_algos.py@compute_grpo_outcome_advantage|compute_grpo_outcome_advantage]] |
| D2 | 岛屿 + MAP-Elites 程序库 | [[openevolve:openevolve/database.py@ProgramDatabase|ProgramDatabase]] |
| D3 | trial 重试与 pass@k | [[harbor:src/harbor/trial/queue.py@TrialQueue|TrialQueue]] |
