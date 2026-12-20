lede: Track D 的背景：当奖励来自 Lean、模拟器或评测脚本时，后训练和搜索系统要解决哪些工程问题——验证器调度与缓存、GRPO、进化式搜索的程序库、agent 评测的可信度。
# 验证器驱动的后训练与搜索

## 问题在哪

| 事实 | 后果 | 题目 |
|---|---|---|
| 验证器（Lean、模拟器）比生成慢，耗时差异大 | 需要 worker 池、超时、缓存，否则 GPU 等验证器 | D1 |
| 超时是基础设施噪声，不是判决 | 把超时当 0 分会教坏模型 | D1 |
| 组内奖励全同时没有梯度 | 浪费 rollout，需要动态采样 | D1 |
| 进化式搜索容易收敛到局部最优 | 需要岛屿隔离和 MAP-Elites 保持多样性 | D2 |
| 评测很贵，LLM 常生成重复代码 | 按代码缓存评测结果 | D2 |
| agent 评测里基础设施经常出错 | 只对基础设施错误重试，否则分数虚高 | D3 |

### 一个 RLVR step

::: flow 验证器在 RL 循环中的位置
cfg cw=195 rh=96 nw=160
n pol 0 0 "策略模型" "每个 prompt 采样 G 次" k=dark
n vp 1 0 "验证器池" "去重、缓存、超时" k=warn
n rw 2 0 "奖励 + mask" "timeout 不计" k=acc
n adv 3 0 "GRPO 优势" "组内标准化" k=pass
n flt 3 1 "动态采样" "丢掉全同的组" k=vio
e pol -> vp
e vp -> rw
e rw -> adv
e adv -> flt dash
e adv:t -> pol:t dash
cap: 对应 verl 的 [[verl:verl/trainer/ppo/core_algos.py@compute_grpo_outcome_advantage|compute_grpo_outcome_advantage]] 和 DAPO 的 filter_groups（[[verl:recipe/dapo/dapo_ray_trainer.py#L207-L230|dapo_ray_trainer.py]]）。
:::

::: callout analogy 判卷老师比学生少
几十个学生（rollout）同时交卷，判卷老师（验证器 worker）只有几个，而且有的卷子特别难判。好的组织方式：一样的卷子只判一次，往年判过的直接查档案，判不完的不算零分；最后每道题内部比较排名，全班都对或都错的题不用于讲评。
:::

## 进化式搜索（D2）

AlphaEvolve / OpenEvolve 用 LLM 改写程序、用评测器打分，程序库决定下一轮从谁出发。岛屿模型让几个种群独立演化，定期交换精英；MAP-Elites 网格按“特征”（代码长度、某个次要指标）分格，每格只留最好的，保证库里有各种风格的解，而不是一堆相似的程序。

## Agent 评测的可信度（D3）

科学 agent 的评测（Terminal-Bench Science、PLE）要在沙箱里跑大量 trial。Harbor 把错误分成三个维度：要不要重试、要不要评分、奖励是否有效。agent 自己的失败（超时、上下文超长）不重试且照常计分；沙箱或 API 的失败重试且不计分。pass@k 用无偏估计量。

## 和练习题的对应关系

| 题目 | 复刻了什么 | 源码 |
|---|---|---|
| D1 | GRPO 组内标准化、单样本组的约定 | [[verl:verl/trainer/ppo/core_algos.py@compute_grpo_outcome_advantage|compute_grpo_outcome_advantage]] |
| D2 | 岛屿继承、格子替换、先规划后迁移 | [[openevolve:openevolve/database.py@ProgramDatabase._add|_add]]、[[openevolve:openevolve/database.py@ProgramDatabase.migrate_programs|migrate_programs]] |
| D3 | 重试判断、退避、pass@k | [[harbor:src/harbor/models/job/config.py@RetryConfig.is_retryable|is_retryable]]、[[harbor:src/harbor/utils/pass_at_k.py@_pass_at_k_for_task|_pass_at_k_for_task]] |
