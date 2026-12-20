lede: 评测科学 agent 就是批量跑 trial：限制并发、只对基础设施错误重试、指数退避、用无偏估计量算 pass@k。重试错了对象，pass@1 会被悄悄变成 pass@k。
# D3 · Agent 评测：并发、重试策略与 pass@k

## 题面速览

- **在系统中的位置**：Harbor（Terminal-Bench 的运行框架）用 [[harbor:src/harbor/trial/queue.py@TrialQueue|TrialQueue]] 调度 trial，重试逻辑在 [[harbor:src/harbor/trial/queue.py@TrialQueue._execute_trial_with_retries|_execute_trial_with_retries]]，重试判断在 [[harbor:src/harbor/models/job/config.py@RetryConfig.is_retryable|RetryConfig.is_retryable]]，pass@k 在 [[harbor:src/harbor/utils/pass_at_k.py@_pass_at_k_for_task|_pass_at_k_for_task]]。Kaggle 的 PLE agent harness 比赛也是同一类问题。
- **你要实现**：`RetryPolicy`（is_retryable、backoff）、`run_job`、`pass_at_k`。`Outcome`、`TrialResult`、`JobResult` 已经给出。
- **难点在这几条规则**：
  1. exclude 优先于 include；include 为 None 表示都可重试。
  2. 退避期间槽位仍被占用；达到 max_retries 或遇到不可重试的异常就停。
  3. pass@k 用无偏估计 1 − C(n−c, k)/C(n, k)；k 只取 2 的幂和 5 的倍数，且不超过最少的试验次数。
  4. 没有有效奖励的 trial 不计入；出现非 0/1 的奖励就返回空。

**验收要点**：exclude 优先 · 指数退避与上限 · 带重试和并发上限的完整调度 · 达到上限停止并保留最后的异常 · 默认不重试 · 空任务 · pass@k 公式与 k 的选择 · 多任务平均与最少次数 · 跳过无效奖励、拒绝非二值 · 与组合数定义一致 · 长时间运行并发从不超限且 FIFO。

## 直觉与类比

::: callout analogy 考场与补考
考场只有几张桌子（并发槽位）。考生按报名顺序入场。停电、电脑死机（基础设施错误）可以重考，重考前休息一会儿，而且休息时桌子仍然给他留着；但“时间到了没写完”（AgentTimeoutError）是考生自己的问题，不能重考——否则每个人都能多考几次，及格率就虚高了。最后统计“k 次里至少过一次”的概率，要用组合数算，而不是直接数。
:::

## 图解：一个 trial 的生命周期

::: flow trial 在槽位里的状态
cfg cw=230 rh=100 nw=155
n q 0 0 "等待槽位" "按提交顺序" k=dark
n run 1 0 "执行一次" "t += duration" k=acc
n ok 2 0 "结束" "记录 reward" k=pass
n chk 1 1 "可重试？" "exclude / include" k=warn
n bo 0 1 "退避" "占着槽位" k=vio
e q -> run
e run -> ok "无异常"
e run -> chk "有异常"
e chk -> bo "是"
e bo -> run dash
e chk:r -> ok:b "否或到上限"
cap: Harbor 在信号量内部重试，所以退避时间也算在这个 trial 的槽位占用里。
:::

## 逐步演示

::: steps 2 个槽位：flaky、ok0、ok1、bad、ok2
::: flow
cfg cw=180 rh=84 nw=140
n s0 0 0 "槽位 0" "" k=acc
n s1 0 1 "槽位 1" "" k=acc
n res 1 0.5 "结果" "" k=pass
e s0 -> res
e s1 -> res
:::
--- step 开局 {hl=s0,s1}
flaky → 槽位 0（t = 0），ok0 → 槽位 1（t = 0）。ok0 跑 10，结束于 10。
--- step flaky 重试两次 {hl=s0}
EnvironmentStartError 可重试：2 + 退避 1 + 2 + 退避 2 + 10 = 17。attempts = 3，最终 reward 1.0。
--- step 后续 trial {hl=s0,s1}
ok1 在槽位 1 空出的 10 开始 → 20；bad 在槽位 0 空出的 17 开始，AgentTimeoutError 在 exclude 里，不重试 → 22；ok2 在 20 开始 → 30。makespan = 30。
--- step pass@k {hl=res}
一个任务 10 次、成功 3 次：pass@2 = 1 − (7×6)/(10×9) ≈ 0.533；k 取 [2, 4, 5, 8, 10]。
:::

## 易错点

- **include 优先于 exclude。** `test_retry_policy_exclude_takes_precedence_over_include` 会抓到。
- **退避时释放槽位。** 后续 trial 会提前开始，调度时间和测试不一致。
- **`attempt == max_retries` 的判断差一。** max_retries = 2 应该一共跑 3 次。
- **pass@k 用经验频率**（把 n 次切成 n/k 组），有偏且要求整除；随机测试会与组合数定义比较。
- **k 取到每个任务各自的 n。** 必须用所有任务中最少的 n。
- **把没有奖励的 trial 当 0 分。** 它们应该不计入分母。

## 三级提示

::: hint 1 I/O 示例与关键问题
```python
p = RetryPolicy(max_retries=3, exclude={"AgentTimeoutError"}, min_wait=1.0, multiplier=2.0)
r = run_job([("flaky", 0), ("ok", 0), ("ok", 1), ("bad", 0), ("ok", 2)], runner, 2, p)
r.results[0]      # TrialResult('flaky', 0, 1.0, None, 3, 0.0, 17.0)
r.makespan        # 30.0
RetryPolicy(min_wait=1, multiplier=2, max_wait=5).backoff(3)   # 5.0
```

#### 关键问题

1. 哪些错误应该重试，哪些不应该？依据是什么？
2. 为什么 pass@k 要用无偏估计量？
3. 退避期间占着槽位，好处和坏处是什么？
4. 为什么 k 不能超过最少的试验次数？
:::

::: hint 2 思路与常见坑
- `run_job`：`free = [0.0] * n_concurrent`；对每个 trial 取 `min(range(n), key=lambda s: (free[s], s))`；循环尝试，按规则 break 或加退避；`free[slot] = t`。
- `pass_at_k`：按任务收集有效奖励；遇到非 0/1 返回 `{}`；`min_n = min(len)`；k 列表 = 2 的幂 ∪ 5 的倍数（≤ min_n）；每个任务用连乘算，再平均。
:::

::: hint 3 详解：答案
::: answer 关键问题答案
1. 依据是“错误是否反映 agent 的能力”。沙箱启动失败、API 限流、网络断开与 agent 无关，应该重试；agent 超时、上下文超长、非零退出码是 agent 自己的结果，重试等于多给机会。Harbor 的错误策略表把 `AgentTimeoutError` 归为“不重试、奖励有效”。
2. 直接数“每 k 次一组里有没有成功”只用了部分组合，方差大，而且要求 n 是 k 的倍数。1 − C(n−c, k)/C(n, k) 对所有大小为 k 的子集求平均，是无偏的。
3. 好处：并发上限是硬约束（沙箱、API 配额都按并发计），重试不会挤占新 trial。坏处：退避期间槽位空转，总时间变长。
4. 某个任务只跑了 n 次，就无法估计 k > n 时的 pass@k；混合不同的 k 会让平均值没有意义。
:::
:::

## 参考解

::: solution solutions/d3_trial_queue.py
{{code: solutions/d3_trial_queue.py}}
:::

## 面试官追问 & 对照源码

- Harbor 的默认不重试列表来自错误策略表：[[harbor:src/harbor/models/trial/error_policy.py@default_retry_exclusions|default_retry_exclusions]]。表里还区分了“是否评分”和“奖励是否有效”。为什么需要三个维度而不是一个？
- Harbor 还支持按 agent 池单独限流（`_agent_pool_semaphores`）：[[harbor:src/harbor/trial/queue.py@TrialQueue._get_agent_pool_semaphore|_get_agent_pool_semaphore]]。什么场景需要两级信号量？
- PLE 比赛按任务评分，并有总时间限制。你会怎么在 harness 里分配预算：先每题跑一次，再把剩余预算给“差一点就过”的题？
- 怎么检测并防止 agent 篡改验证器（例如改测试文件）？
