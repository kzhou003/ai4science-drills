# ai4science-drills

Twelve one-hour drills that each rebuild one systems mechanism from AI-for-science companies and open-source projects: bit-sliced verification and reaction depth for quantum circuits (Qualtran / kickmix), repetition-code decoding (PyMatching), periodic cell lists, grouped MoLE batching (fairchem UMA, issue #2305) and in-flight batching (TorchSim, #644), triangle-multiplication chunking and chunk tuning (OpenFold3), length bucketing with OOM bisection (Boltz, #167), MSA/GPU decoupling (OpenFold3, #421), verifier rewards with GRPO (verl), a MAP-Elites program database (OpenEvolve), and agent-eval retries with pass@k (Harbor). Every drill mirrors code at a pinned commit and runs on CPU. Quick start: `./check.sh a1`. The rest of this README is in Chinese.

---

12 道一小时的核心实现题，每题复刻 AI4Science 公司和开源项目里的一个系统机制，对照固定版本的真实代码。只需要 CPU 和 numpy。

- 本地浏览：打开 `index.html` · PDF：`ai4science-drills.pdf`
- `mine/` 接口骨架 · `tests/` 验收测试 · `solutions/` 带注释的参考解
- 每题的讲解与提示：`hints/<stem>.html`；领域知识：`knowledge/`（总览、量子、科学模型推理、验证器）

## 快速开始

    python3 -m venv .venv && .venv/bin/pip install pytest numpy
    ./check.sh a1                # 测你写的 mine/a1_*.py
    ./check.sh a1 --solutions    # 测参考解
    ./check.sh all

## 目录结构

    drills.json          题目、track、固定版本（pins）的唯一配置
    mine/                你写代码的地方（骨架，全部 raise NotImplementedError）
    tests/               验收测试（确定性，整套几秒内跑完）
    solutions/           参考解，注释讲“为什么”
    src/                 页面源文件（index、knowledge、hints）
    index.html knowledge/ hints/ ai4science-drills.pdf   构建产物

## 怎么做一道题

1. 读讲解页（5–10 分钟）：题面速览、类比、图解、逐步演示。
2. 在 `mine/` 里实现，限时为下表的分钟数。docstring 就是完整规范。
3. 跑测试；卡住 10–15 分钟再按 L1 → L2 → L3 看提示。
4. 对照参考解，再读“面试官追问 & 对照源码”里的真实代码和 issue。

## 进度表

| ✓ | 编号 | 题目 | 分钟 | 难度 | 对照 |
|---|----|------|-----|-----|------|
| ☐ | A1 | 位切片可逆线路模拟与等价验证 | 55 | 中 | kickmix `Sim` / `CircuitFuzzer` |
| ☐ | A2 | 流式 reaction depth 与 Toffoli 计数 | 45 | 中 | kickmix `compute_reaction_depth`、Qualtran #1993 |
| ☐ | A3 | 重复码的带权最小匹配解码与逻辑错误率 | 55 | 中 | PyMatching `Matching.decode` |
| ☐ | B1 | 周期边界的 linked-cell 邻居表（多体系 batch） | 55 | 中 | TorchSim `torch_nl_linked_cell` |
| ☐ | B2 | MoLE 线性层：从逐体系循环到分组批量 | 50 | 中 | fairchem `MOLE.forward`、#2305 |
| ☐ | B3 | 显存估计、装箱与 in-flight 批调度 | 55 | 中 | TorchSim `InFlightAutoBatcher`、#644 |
| ☐ | C1 | 三角乘法更新：分块计算与 chunk size 调优 | 50 | 中 | OpenFold3 `_combine_projections` / `ChunkSizeTuner` |
| ☐ | C2 | 显存模型、长度分桶与 OOM 二分重试 | 50 | 中 | Boltz OOM 处理、#167 |
| ☐ | C3 | MSA 预计算与 GPU 推理解耦的流水线模拟 | 50 | 中 | OpenFold3 `predict` / `align_msa_server`、#421 |
| ☐ | D1 | 验证器池、结果缓存与 GRPO 优势 | 50 | 中 | verl `compute_grpo_outcome_advantage` |
| ☐ | D2 | MAP-Elites 程序库：岛屿、精英替换、迁移 | 60 | 难 | OpenEvolve `ProgramDatabase` |
| ☐ | D3 | Agent 评测：并发、重试策略与 pass@k | 50 | 中 | Harbor `TrialQueue` / `pass_at_k` |

建议顺序：先读总览，做 A1、B1、C1、D1，再按目标方向选主线（量子 / 材料模拟 / 药物发现平台 / 后训练与 agent）。

## 重新生成页面

    bash ~/.claude/skills/practice-drills-zh/toolkit/run.sh build_drills.py drills.json --strict --pdf

## License

原创内容（题目、测试、参考解、页面）采用 MIT。链接到的上游代码遵循各自的许可证（Qualtran、PyMatching、TorchSim、OpenFold3、verl、OpenEvolve、Harbor 为 Apache-2.0；fairchem、Boltz 为 MIT；模型权重另有许可）。
