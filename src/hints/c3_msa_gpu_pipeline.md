lede: 一次结构预测 = CPU 上的 MSA 检索 + GPU 上的推理。串行跑时 GPU 在等 MSA；拆成两段流水并缓存相同序列，GPU 才真正忙起来；把 MSA 全部预先算完再申请 GPU，端到端更慢但 GPU 占用时间最短（OpenFold3 issue #421）。
# C3 · MSA 预计算与 GPU 推理解耦的流水线模拟

## 题面速览

- **在系统中的位置**：OpenFold3 的 [[openfold3:openfold3/run_openfold.py@predict|predict]] 默认在同一次运行里调 MSA 服务再推理；[[openfold3:openfold3/run_openfold.py@align_msa_server|align_msa_server]] 只算 MSA。issue #421 指出 HPC 的 GPU 节点通常不能联网，用户需要像 AlphaFold3 `--norun_inference` 那样把两段拆到不同机器上。
- **你要实现**：`coupled`、`decoupled`、`precompute` 三种部署方式的确定性模拟。`Job`、`Result` 已经给出。
- **难点在这几条规则**：
  1. CPU 阶段按任务顺序分给最早空闲的 worker（并列取编号最小）。
  2. 相同 key 的任务复用 MSA，包括“还在算”的那一次：ready 时间等于原任务的完成时间。
  3. GPU 按提交顺序执行；decoupled 时 start = max(GPU 空闲, ready)，precompute 时还要等所有 MSA 完成。
  4. `gpu_node_time`：precompute 只算第二阶段。

**验收要点**：耦合部署的时间与重复计算 · 解耦流水线的完成时刻 · 缓存命中要等进行中的 MSA · 不缓存时重复计算 · worker 分配顺序 · 预计算端到端更慢但 GPU 占用更短 · GPU 密集负载收益有限 · 空任务 · 80 个随机任务上的不变量。

## 直觉与类比

::: callout analogy 洗菜和炒菜
一个厨师自己洗一道菜、炒一道菜（耦合），灶台有一半时间空着。请两个帮工专门洗菜（CPU worker），厨师只炒（GPU），灶台就一直有活。同一种菜点了三份，只洗一次（缓存）；第二份点单时第一份还在洗，也只能等它洗完。另一种做法是“先把今天所有的菜洗好，再租灶台”：总时间更长，但灶台只租了炒菜那段时间。
:::

## 图解：三种部署

::: flow 耦合 / 解耦 / 预计算
cfg cw=200 rh=96 nw=165
n jobs 0 1 "任务队列" "key, msa, gpu" k=dark
n cp 1 0 "coupled" "MSA→GPU 串行" k=todo
n cpu 1 1 "CPU worker 池" "MSA + 缓存" k=acc
n gpu 2 1 "GPU（decoupled）" "按提交顺序" k=pass w=1.1
n bar 2 2 "全部 MSA 完成" "precompute 的屏障" k=warn
n gpu2 3 2 "GPU 第二阶段" "只占这一段" k=pass
e jobs -> cp
e jobs -> cpu
e cpu -> gpu
e cpu -> bar
e bar -> gpu2
cap: decoupled 的 GPU 从 t=0 起被占用（即使在等）；precompute 的 GPU 只在屏障之后被占用。
:::

## 逐步演示

::: steps 6 个任务、2 个 CPU worker：A(30,10) B(20,10) A(30,10) C(40,10) B(20,10) D(10,10)
::: flow
cfg cw=180 rh=84 nw=140
n w0 0 0 "worker 0" "" k=acc
n w1 0 1 "worker 1" "" k=acc
n g 1 0.5 "GPU" "" k=pass
e w0 -> g
e w1 -> g
:::
--- step coupled {hl=g}
每个任务 MSA + 推理串行：30+10, 20+10, …，makespan = 210，MSA 做了 6 次，GPU 实际只忙 60。
--- step CPU 阶段 {hl=w0,w1}
j1(A) → w0 [0, 30]；j2(B) → w1 [0, 20]；j3 是 A，复用，ready = 30；j4(C) → w1 [20, 60]；j5 是 B，ready = 20；j6(D) → w0 [30, 40]。MSA 只做了 4 次。
--- step GPU 阶段（decoupled） {hl=g}
j1 在 30 开始 → 40；j2 → 50；j3 → 60；j4 要等 ready = 60 → 70；j5 → 80；j6 → 90。makespan = 90。
--- step precompute {hl=w0,w1,g}
所有 MSA 在 60 完成，GPU 从 60 开始连续跑 6 个任务：makespan = 120，但 `gpu_node_time` 只有 60——GPU 没有一秒在等。
:::

## 易错点

- **缓存命中的任务 ready = 0。** 原任务的 MSA 可能还没算完；`test_cache_hit_waits_for_the_in_flight_msa_of_the_same_sequence` 会抓到。
- **worker 并列时随便选。** 规则是编号最小。
- **GPU 按 ready 时间排序而不是提交顺序。** 规则是 FIFO；随机测试检查完成时刻单调。
- **precompute 的 gpu_node_time 用了 makespan。** 只算第二阶段。
- **空任务列表时 `max()` 报错。**

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
J = [Job("j1","A",30,10), Job("j2","B",20,10), Job("j3","A",30,10),
     Job("j4","C",40,10), Job("j5","B",20,10), Job("j6","D",10,10)]
coupled(J).makespan          # 210
decoupled(J, 2).finish       # {'j1': 40, 'j2': 50, 'j3': 60, 'j4': 70, 'j5': 80, 'j6': 90}
precompute(J, 2)             # makespan 120, gpu_node_time 60, msa_runs 4
```

#### 关键问题

1. 解耦之后，makespan 的下界是什么？
2. 什么样的负载从解耦中收益最大，什么样的几乎没有收益？
3. precompute 端到端更慢，为什么还可能更好？
4. 缓存的 key 应该是什么？只用序列字符串够吗？
:::

::: hint 2 思路与常见坑
- 共享的 `_cpu_stage(jobs, n_cpu, cache)`：`free = [0]*n_cpu`，`first_ready = {}`；命中缓存用 `first_ready[key]`；否则 `w = min(range(n), key=lambda k: (free[k], k))`。
- decoupled：`gpu_free = 0`；`start = max(gpu_free, ready[id])`。
- precompute：`all_done = max(ready)`；`start = max(gpu_free, all_done)`。
- Result 的四个字段按 docstring 计算，空列表时都是 0。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. max(Σ gpu_time + 第一个任务的 MSA 时间, MSA 阶段总时长 + 最后一个任务的 gpu_time)——GPU 和 CPU 中较忙的那一方决定。
2. MSA 时间和 GPU 时间相当、且有大量重复序列（一个靶点配大量配体）时收益最大。GPU 密集（推理远长于 MSA）时只能省下第一个 MSA：测试里 330 → 305。
3. GPU 按小时计费、或者在 HPC 上排队时，占用时长才是成本。GPU 节点不联网时，precompute 是唯一可行的方式。
4. 至少要包括序列、MSA 数据库版本、检索参数（以及模板设置）。只用序列字符串，数据库更新后会复用过期结果。
:::
:::

## 参考解

::: solution solutions/c3_msa_gpu_pipeline.py
{{code: solutions/c3_msa_gpu_pipeline.py}}
:::

## 面试官追问 & 对照源码

- issue #421 里还提到：OpenFold3 默认在预测后删除模板文件，却把路径写进 `inference_query_set.json`。设计一个“MSA 与模板的产物目录”：哪些该缓存、谁负责清理？
- 如果 GPU 不必严格按提交顺序（谁的 MSA 先好就先跑谁），makespan 会怎样？对用户的公平性有什么影响？
- MSA 服务（ColabFold 服务器）有速率限制。CPU worker 数增加到多少以后，瓶颈会转移到远程服务？
- 再加一级：多块 GPU、按 C2 分桶凑 batch。你的模拟器需要增加哪些状态？
