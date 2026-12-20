"""C3 · MSA 预计算与 GPU 推理解耦的流水线模拟 — reference solution.

AlphaFold3 类模型的一次预测分两段：先做 MSA / 模板检索（CPU、大数据库 I/O 或远程 MSA 服务，
可能几分钟），再做 GPU 推理。OpenFold3 issue #421 提到：HPC 的 GPU 节点常常不能联网，用户需要
“只做 MSA、不跑推理”的模式（AlphaFold3 的 --norun_inference），把两段放到不同机器上。
这道题用确定性的离散事件模拟比较三种部署方式：

- coupled(jobs)：一个 GPU 节点上串行，每个任务先 MSA 再推理，GPU 在 MSA 期间空转；不缓存。
- decoupled(jobs, n_cpu, cache=True)：n_cpu 个 CPU worker 做 MSA，一块 GPU 按任务顺序推理，
  两段流水并行；GPU 从 t=0 起就被占用（等待也算）。
- precompute(jobs, n_cpu, cache=True)：先用 CPU 把所有 MSA 做完，再申请 GPU 跑全部推理
  （两阶段，GPU 只在第二阶段占用）。

规则（测试会检查）：
- Job(id, key, msa_time, gpu_time)：key 相同表示同一条序列，MSA 结果可复用。
- CPU 阶段（decoupled 和 precompute 相同）：按任务顺序处理。cache=True 且 key 已出现过 →
  不做 MSA，ready = 第一个该 key 任务的 MSA 完成时间；否则分给“最早空闲”的 worker（同时空闲取编号
  最小），start = 该 worker 空闲时刻，ready = start + msa_time。msa_runs = 实际做 MSA 的次数。
- GPU 阶段：一块 GPU，按任务顺序；decoupled 中 start = max(GPU 空闲时刻, ready)；
  precompute 中 start = max(GPU 空闲时刻, 所有 MSA 完成的时刻)。finish[id] = start + gpu_time。
- coupled：t 从 0 起，每个任务 t += msa_time 再 t += gpu_time，finish[id] = t；msa_runs = 任务数。
- Result(makespan, gpu_busy, gpu_node_time, msa_runs, finish)：
  makespan = 最晚的 finish（无任务时为 0）；gpu_busy = Σ gpu_time；
  gpu_node_time = GPU 节点需要被占用的时长：coupled 与 decoupled 等于 makespan；
  precompute 等于 makespan − 所有 MSA 完成的时刻。

API
    Job(id, key, msa_time, gpu_time)                          given（NamedTuple）
    Result(makespan, gpu_busy, gpu_node_time, msa_runs, finish)  given（NamedTuple）
    coupled(jobs) -> Result
    decoupled(jobs, n_cpu, cache=True) -> Result
    precompute(jobs, n_cpu, cache=True) -> Result
"""
from __future__ import annotations

from typing import NamedTuple, Sequence


class Job(NamedTuple):
    id: str
    key: str
    msa_time: float
    gpu_time: float


class Result(NamedTuple):
    makespan: float
    gpu_busy: float
    gpu_node_time: float
    msa_runs: int
    finish: dict


def coupled(jobs: Sequence[Job]) -> Result:
    t = 0.0
    finish = {}
    for j in jobs:
        # MSA 期间 GPU 被占着却没活干：这就是“耦合部署”的浪费。
        t += j.msa_time
        t += j.gpu_time
        finish[j.id] = t
    return Result(t, sum(j.gpu_time for j in jobs), t, len(jobs), finish)


def _cpu_stage(jobs: Sequence[Job], n_cpu: int, cache: bool):
    """返回 (每个任务的 ready 时间, msa_runs, 所有 MSA 完成时刻)。"""
    free = [0.0] * n_cpu
    first_ready: dict[str, float] = {}
    ready = {}
    runs = 0
    for j in jobs:
        if cache and j.key in first_ready:
            # 同一条序列（常见于对一个靶点筛大量配体）只做一次 MSA。缓存命中的任务也要等
            # 原任务的 MSA 做完——“正在算”和“算完了”都要能被复用（in-flight 去重）。
            ready[j.id] = first_ready[j.key]
            continue
        w = min(range(n_cpu), key=lambda k: (free[k], k))
        end = free[w] + j.msa_time
        free[w] = end
        runs += 1
        ready[j.id] = end
        first_ready.setdefault(j.key, end)
    all_done = max(ready.values(), default=0.0)
    return ready, runs, all_done


def decoupled(jobs: Sequence[Job], n_cpu: int, cache: bool = True) -> Result:
    ready, runs, _ = _cpu_stage(jobs, n_cpu, cache)
    gpu_free = 0.0
    finish = {}
    for j in jobs:
        # GPU 严格按提交顺序：简单、可预测；代价是排在前面的任务 MSA 慢时，后面已就绪的也得等。
        start = max(gpu_free, ready[j.id])
        gpu_free = start + j.gpu_time
        finish[j.id] = gpu_free
    makespan = max(finish.values(), default=0.0)
    return Result(makespan, sum(j.gpu_time for j in jobs), makespan, runs, finish)


def precompute(jobs: Sequence[Job], n_cpu: int, cache: bool = True) -> Result:
    _, runs, all_done = _cpu_stage(jobs, n_cpu, cache)
    gpu_free = all_done
    finish = {}
    for j in jobs:
        start = max(gpu_free, all_done)
        gpu_free = start + j.gpu_time
        finish[j.id] = gpu_free
    makespan = max(finish.values(), default=0.0)
    # 端到端更慢（没有流水），但 GPU 只在第二阶段申请：按 GPU 小时计费或排队时，这往往更划算。
    return Result(makespan, sum(j.gpu_time for j in jobs), makespan - all_done if jobs else 0.0,
                  runs, finish)
