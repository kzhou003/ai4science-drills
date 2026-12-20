lede: Track B 和 C 的背景：原子势模型怎么被用在分子动力学里，结构预测模型的显存为什么是 N²，以及这两类“科学模型推理”和 LLM serving 有什么不同。
# 科学模型推理：原子势模拟与结构预测

## 问题在哪

| 事实 | 后果 | 题目 |
|---|---|---|
| 原子势的输入是 cutoff 内的邻居图 | 每个 MD 步都要建图，O(N²) 搜索不可接受 | B1 |
| 一个 batch 里有很多小体系 | 逐体系的小 kernel 让 GPU 被 CPU 发射速度卡住 | B2 |
| 体系大小、收敛步数各不相同 | 需要按显存估计做批调度，收敛的离开、新的补进来 | B3 |
| 结构模型的 pair 表示是 N×N×C | 显存 ∝ N²，长序列先 OOM | C1、C2 |
| 结构预测前要做 MSA 检索 | CPU 段和 GPU 段耦合时 GPU 空转 | C3 |

### 原子势在 MD 里的一步

::: flow 一个 MD 步
cfg cw=195 rh=96 nw=160
n pos 0 0 "坐标" "N 个原子" k=dark
n nl 1 0 "邻居表" "linked cell（B1）" k=acc
n mdl 2 0 "原子势推理" "能量、力（B2）" k=teal
n int 3 0 "积分器" "velocity Verlet" k=pass
n bat 2 1 "批调度" "多体系拼 batch（B3）" k=warn
e pos -> nl
e nl -> mdl
e mdl -> int
e int:t -> pos:t dash
e bat -> mdl dash
cap: 推理只是一步里的一部分；建图、批处理、和积分器之间的数据搬运同样重要。TorchSim 把这些放在一个纯 PyTorch 的批量引擎里（[[torchsim:torch_sim/integrators/md.py@velocity_verlet_step|velocity_verlet_step]]）。
:::

::: callout analogy 同时照看很多锅汤
批量 MD 像一个厨师同时照看几百锅汤：每锅大小不同（原子数）、熬好的时间不同（收敛步数）。灶台总功率有限（显存）。熬好的端走、新的放上（in-flight batching）；每次加调料（kernel launch）都要走过去一趟，锅越多越要“一次给一排锅加料”（分组批量）。
:::

## 结构预测模型的显存

AlphaFold3 类模型（OpenFold3、Boltz、Chai、Protenix）对 N 个 token 维护一个 N×N×C 的 pair 表示，三角乘法和三角注意力在上面反复做 O(N³) 的计算。和 LLM serving 比：

| | LLM serving | 结构模型推理 |
|---|---|---|
| 主要显存 | KV cache，随生成增长 | pair 表示，随 N² 一次性分配 |
| 请求长度差异 | 中等 | 两个数量级（几十到几千 token） |
| 单请求能否占满 GPU | 通常不能 | 长序列时可以 |
| 常用手段 | paged KV、continuous batching | 分块（C1）、分桶（C2）、上下文并行、低显存模式 |

::: flow 一次结构预测请求
cfg cw=195 rh=96 nw=160
n in 0 0 "序列 / 复合物" "N 个 token" k=dark
n msa 1 0 "MSA / 模板" "CPU、远程服务（C3）" k=acc
n trunk 2 0 "Pairformer" "N×N×C，分块（C1）" k=warn
n diff 3 0 "扩散采样" "多步、多样本" k=teal
n sch 2 1 "分桶与 OOM 处理" "C2" k=vio
e in -> msa
e msa -> trunk
e trunk -> diff
e sch -> trunk dash
cap: cuEquivariance 的融合 kernel 解决主干的计算速度；分块和分桶解决显存与吞吐；MSA 解耦解决 GPU 利用率。
:::

## 和练习题的对应关系

| 题目 | 复刻了什么 | 源码 |
|---|---|---|
| B1 | linked-cell 邻居搜索 | [[torchsim:torch_sim/transforms.py@build_linked_cell_neighborhood|build_linked_cell_neighborhood]] |
| B2 | MoLE 层的逐体系 matmul | [[fairchem:packages/fairchem-core/src/fairchem/core/models/uma/nn/mole.py@MOLE.forward|MOLE.forward]] |
| B3 | best-fit 装箱、in-flight 准入 | [[torchsim:torch_sim/autobatching.py@to_constant_volume_bins|to_constant_volume_bins]]、[[torchsim:torch_sim/autobatching.py@InFlightAutoBatcher._admit_groups|_admit_groups]] |
| C1 | 三角乘法的原地分块、chunk 调优 | [[openfold3:openfold3/core/model/layers/triangular_multiplicative_update.py@BaseTriangleMultiplicativeUpdate._combine_projections|_combine_projections]] |
| C2 | OOM 捕获与失败计数 | [[boltz:src/boltz/model/models/boltz2.py#L1124-L1129|boltz2.py]] |
| C3 | MSA 与推理分开运行 | [[openfold3:openfold3/run_openfold.py@predict|predict]] |
