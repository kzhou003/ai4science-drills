## 怎么用

每道题复刻一个真实开源项目里的机制，限时 45–60 分钟：

1. 读讲解页（5–10 分钟）：题面速览、类比、图解、逐步演示。
2. 在 `mine/<stem>.py` 里实现。函数签名和 docstring 已经写好，docstring 就是完整规范。
3. 跑测试：`./check.sh a1`。卡住 10–15 分钟，再按 L1 → L2 → L3 的顺序看提示。
4. 对照参考解，再读“面试官追问 & 对照源码”里的真实代码和 issue。

## 环境

```
python3 -m venv .venv && .venv/bin/pip install pytest numpy
./check.sh a1                 # 测你写的 mine/a1_*.py
./check.sh a1 --solutions     # 测参考解
./check.sh all                # 全部
```

只需要 CPU 和 numpy；所有测试是确定性的，整套在几秒内跑完。

## 建议顺序

- 先读 [总览](knowledge/overview.html)，再做每个 track 的第一题（A1、B1、C1、D1）。
- 然后按目标选主线：量子（A2、A3）、材料与模拟（B2、B3）、药物发现平台（C2、C3）、后训练与 agent（D2、D3）。
- 题目之间没有硬依赖。B3 会用到 B1 里“显存 ∝ 邻居数”的直觉；C2 和 C1 都在处理 O(N²) 显存；D1 和 D3 都在处理“基础设施错误不等于失败”。

## 做完之后

每道题的追问里都列出了对应的开源 issue（Qualtran #1987 / #1993、fairchem #2305、TorchSim #644、OpenFold3 #421、Boltz #167）。做完题再去读这些 issue，你已经有足够的背景去复现问题、提方案和 PR。
