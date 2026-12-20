lede: TorchSim 把几百个体系拼成一个 batch 做 MD / 结构弛豫：先估计每个体系的显存，再离线装箱或在线“收敛一个、补进一个”。这道题让你亲手看到队头阻塞为什么会让显存用不满（issue #644），以及“插队”的代价。
# B3 · 显存估计、装箱与 in-flight 批调度

## 题面速览

- **在系统中的位置**：[[torchsim:torch_sim/autobatching.py@calculate_memory_scalers|calculate_memory_scalers]] 给每个体系一个显存代理指标；[[torchsim:torch_sim/autobatching.py@to_constant_volume_bins|to_constant_volume_bins]] 做离线装箱；[[torchsim:torch_sim/autobatching.py@InFlightAutoBatcher|InFlightAutoBatcher]] 做在线调度，准入逻辑在 [[torchsim:torch_sim/autobatching.py@InFlightAutoBatcher._admit_groups|_admit_groups]]。
- **你要实现**：`memory_scaler`、`best_fit_decreasing`、`InFlightBatcher`（first_batch、next_batch、utilization、completed_order）。
- **难点在这几条规则**：
  1. best fit decreasing：大的先放，放进“放得下的箱子里最满的那个”。
  2. 在线准入按队列顺序；放不下时默认立即停止（队头阻塞），`skip_ahead=True` 时跳过它继续找。
  3. 完成 = 收敛或迭代数达到上限；剩下的保持相对顺序。
  4. 单个体系超过预算必须报错，否则会永远堵在队头。

**验收要点**：两种显存指标 · best fit 的选择与平局 · 超大物体报错 · 首批准入 · 收敛离开与队头阻塞 · 阻塞与插队对比 · 被跳过的保持原位 · 迭代上限 · 超大体系报错 · 长度检查 · 300 个体系的长时间模拟：每个只完成一次、预算从不超 · 插队前期利用率高但总步数更多。

## 直觉与类比

::: callout analogy 餐厅排队
桌子总容量固定（显存预算），客人按到达顺序排队（体系队列）。默认规则：队首是 8 人桌，现在只空出 4 个位子，那么后面的 2 人组也不能先进——公平，但餐厅半空（队头阻塞）。插队规则：让 2 人组先坐，座位利用率上去了，但 8 人组可能一直等到打烊才进去，最后餐厅只剩他们一桌慢慢吃（长尾）。
:::

## 图解：一次 next_batch

::: flow in-flight 调度的一步
cfg cw=195 rh=96 nw=160
n run 0 0 "当前 batch" "跑完一步" k=dark
n conv 1 0 "收敛判断" "converged 或超迭代" k=acc
n done 1 1 "completed" "按 batch 顺序" k=pass
n keep 2 0 "剩余体系" "保持相对顺序" k=acc
n adm 3 0 "按队列准入" "总量 ≤ max_scaler" k=warn
n nxt 4 0 "新 batch" "剩余 + 新来的" k=pass
e run -> conv
e conv -> done "完成"
e conv -> keep
e keep -> adm
e adm -> nxt
cap: 准入时队头放不下：默认停止（TorchSim 的 `_admit_groups` 在这里 `break`）；`skip_ahead` 跳过它继续找。
:::

## 逐步演示

::: steps scalers = [4, 3, 2, 5, 1]，max_scaler = 10
::: flow
cfg cw=210 rh=84 nw=140
n q 0 0 "队列" "等待中" k=warn
n b 1 0 "batch" "运行中" k=acc
n c 2 0 "completed" "" k=pass
e q -> b "准入"
e b -> c "收敛"
:::
--- step first_batch {hl=b,q}
4 + 3 + 2 = 9 ≤ 10，再加 5 就超了：batch = `[0, 1, 2]`，利用率 0.9，队列 `[3, 4]`。
--- step 体系 1 收敛 {hl=b,c}
`next_batch([False, True, False])` → 完成 `[1]`，剩 `[0, 2]`，占用 6。
--- step 准入：队头阻塞 {hl=q,b}
队头是体系 3（5）：6 + 5 = 11 > 10，放不下，立即停止。体系 4（1）明明放得下，也只能等：batch = `[0, 2]`，利用率只有 0.6。
--- step 体系 0 收敛 {hl=b,q,c}
`next_batch([True, False])` → 完成 `[0]`，剩 `[2]`（2）。2 + 5 + 1 = 8 ≤ 10：batch = `[2, 3, 4]`，利用率 0.8。
:::

## 易错点

- **best fit 选了“剩余最多”的箱子**（那是 worst fit），或选第一个放得下的（first fit）：测试的装箱结果不同。
- **排序不稳定**导致同重量物体的顺序变化。
- **队头放不下时继续往后找**（默认模式下）：违背 TorchSim 的行为，`test_converged_systems_leave_and_queue_head_blocks_when_it_does_not_fit` 会抓到。
- **插队时把被跳过的体系挪到队尾。** 它应该保持原位，下次优先考虑。
- **迭代计数在判断完成之后才加 1**，导致多跑一步。
- **边遍历边删除** `current`。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
best_fit_decreasing({"a": 6, "b": 5, "c": 4, "d": 3, "e": 2}, 10)
# [{'a': 6, 'c': 4}, {'b': 5, 'd': 3, 'e': 2}]
b = InFlightBatcher([4, 3, 2, 5, 1], max_scaler=10)
b.first_batch()                      # [0, 1, 2]
b.next_batch([False, True, False])   # ([0, 2], [1])
b.next_batch([True, False])          # ([2, 3, 4], [0])
```

#### 关键问题

1. `n_atoms_x_density` 为什么是 n²/V？
2. best fit 为什么选最满的箱子？
3. 队头阻塞的好处和坏处各是什么？
4. 为什么单个体系超过预算必须报错？
:::

::: hint 2 思路与常见坑
- `best_fit_decreasing`：`items.sort(key=lambda kv: -kv[1])`（稳定）；对每个物体找所有 `sum + w ≤ max` 的箱子，取 sum 最大的（并列取下标小的），没有就开新箱。
- `InFlightBatcher`：`pending` 列表、`current` 列表、`iterations` 数组、`completed_order`。
- `_admit`：`total = 当前总和`；遍历 pending：放得下就加入；放不下时，默认把它和后面的全部留在 pending 并停止；skip_ahead 时只把它留下、继续看下一个。
- `next_batch`：先全部 +1，再按 converged / 上限分成 done 和 keep，然后准入。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 半径截断的模型，每个原子的邻居数 ∝ 数密度 n/V，边数 ≈ n × n/V。显存主要花在边上。
2. 把剩余空间最小的箱子填满，大块空间留给后面可能出现的大物体，总箱数更少。
3. 好处：先到先服务，大体系不会饿死，行为可预测。坏处：队头的大体系放不下时，后面的小体系也进不来，显存闲置。测试里的 300 体系模拟显示：插队前半程利用率高约 10 个百分点，但大体系被挤到最后，总步数反而从 1,463 增加到 1,489。
4. 它永远放不进任何 batch：默认模式下会一直堵在队头，调度器空转；插队模式下会被无限跳过。提前报错让用户调大预算或拆分体系。
:::
:::

## 参考解

::: solution solutions/b3_inflight_batcher.py
{{code: solutions/b3_inflight_batcher.py}}
:::

## 面试官追问 & 对照源码

- `max_scaler` 怎么来？TorchSim 的 [[torchsim:torch_sim/autobatching.py@estimate_max_memory_scaler|estimate_max_memory_scaler]] 会实测。你会怎么设计这个“逐步加大直到 OOM”的探测，并留出安全余量？
- 完成的体系要把 autograd 图断开，否则每个完成的体系都会钉住一份前向图、慢慢把显存吃光——TorchSim 在 `next_batch` 里专门做了 `detach_state_graph`（见 [[torchsim:torch_sim/autobatching.py@InFlightAutoBatcher.next_batch|next_batch]]）。为什么只有 UMA 这类返回带梯度能量的模型会触发？
- 怎么在“公平”和“利用率”之间折中？（老化：等待越久优先级越高；或者限制每个体系被跳过的次数。）
- 和 LLM serving 的 continuous batching 对比：这里的“请求长度”是什么？什么相当于 KV cache？
