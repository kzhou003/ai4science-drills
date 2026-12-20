"""D2 · MAP-Elites 程序库：岛屿、精英替换、迁移、评测缓存 — your implementation (run ./check.sh d2).

AlphaEvolve / OpenEvolve 的循环：从程序库里挑父代 → LLM 改写 → 评测器打分 → 放回程序库。
程序库决定了搜索是“一路爬山”还是“保持多样性”。OpenEvolve 的 `ProgramDatabase` 用两层结构：
- 岛屿（island）：几个互相隔离的种群，子代留在父代的岛上；每隔几代把各岛最好的程序复制到相邻岛。
- MAP-Elites 网格：每个岛按若干“特征”（如代码长度、某个指标）把程序分进格子，每个格子只留最好的一个。
评测往往是最贵的一步（跑 kernel、跑模拟、跑 Lean），所以按代码内容缓存评测结果也很重要。

规则（测试会检查）：
- Program(id, code, score, features, parent_id=None)（given）：score 为 None 表示评测失败；
  features 是 {维度名: 数值}。
- ProgramDB(n_islands, feature_ranges, bins, migration_interval, migration_rate)：
  feature_ranges = {维度: (lo, hi)}，维度顺序按字典插入顺序。
  * cell(features)：每个维度 bin = int((v - lo) / (hi - lo) * bins)，再截到 [0, bins-1]；返回 tuple。
  * add(prog, target_island=None) -> 岛号 或 None：
    岛号 = target_island；否则若 parent_id 是库中程序，继承父代的岛；否则用 current_island（初始 0）。
    格子空 → 放入；格子已有程序 → 新程序更好才替换（见 better），否则拒绝并返回 None（被拒程序不存入库）。
    被替换的程序从库中删除。
  * better(p, q)：有分数的胜过没分数的；都有分数时分数高者胜；相等（含都为 None）不算更好。
  * get(id)、island_members(i)（该岛当前所有程序 id，按加入顺序）、best()（全库最好；都失败或空库返回 None；
    同分取先加入的）。
  * end_generation(i)：岛 i 的代数 +1。should_migrate()：max(各岛代数) − 上次迁移时的 max 代数 >= interval。
  * migrate()：先为每个岛规划迁移者（只看非迁移副本；按分数从高到低，失败的排最后，同分按加入顺序），
    数量 k = max(1, int(岛内非副本数 × migration_rate))；目标岛是 (i+1)%n 和 (i-1)%n（相同则只算一次）。
    规划完再执行：目标岛已有完全相同 code 的程序就跳过；否则复制一份，id = f"{原id}@{目标岛}"，
    标记为迁移副本，用 add(copy, target_island=目标岛) 放入（同样受格子替换规则约束）。
    迁移副本不会再被迁移。最后记录本次迁移时的 max 代数。n_islands == 1 时什么也不做。
- EvalCache(fn)：evaluate(code) 对相同 code 只调用 fn 一次；calls 记录 fn 的调用次数。

API
    Program(id, code, score, features, parent_id=None)        given（dataclass）
    ProgramDB(n_islands, feature_ranges, bins, migration_interval, migration_rate)
        .add(prog, target_island=None) .cell(features) .better(p, q) .get(id)
        .island_members(i) .best() .end_generation(i) .should_migrate() .migrate()
        .current_island（可读写）
    EvalCache(fn).evaluate(code)；.calls
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional


@dataclass
class Program:
    id: str
    code: str
    score: Optional[float]
    features: dict
    parent_id: Optional[str] = None
    island: Optional[int] = None
    migrant: bool = False
    order: int = field(default=0, repr=False)


class ProgramDB:
    def __init__(self, n_islands: int, feature_ranges: dict, bins: int,
                 migration_interval: int, migration_rate: float) -> None:
        raise NotImplementedError("ProgramDB.__init__")

    def cell(self, features: dict) -> tuple:
        raise NotImplementedError("ProgramDB.cell")

    @staticmethod
    def better(p: Program, q: Program) -> bool:
        # 失败的评测永远排在有效分数之后：否则一个返回 score=0 的报错程序可能顶掉一个
        # 分数为负的有效程序（OpenEvolve 的 _program_rank_key 修过这个问题）。
        raise NotImplementedError("ProgramDB.better")

    def add(self, prog: Program, target_island: Optional[int] = None) -> Optional[int]:
        raise NotImplementedError("ProgramDB.add")

    def get(self, pid: str) -> Optional[Program]:
        raise NotImplementedError("ProgramDB.get")

    def island_members(self, i: int) -> list[str]:
        raise NotImplementedError("ProgramDB.island_members")


    def best(self) -> Optional[Program]:
        raise NotImplementedError("ProgramDB.best")

    def end_generation(self, i: int) -> None:
        raise NotImplementedError("ProgramDB.end_generation")

    def should_migrate(self) -> bool:
        raise NotImplementedError("ProgramDB.should_migrate")

    def migrate(self) -> None:
        raise NotImplementedError("ProgramDB.migrate")


class EvalCache:
    """按代码内容缓存评测结果。"""

    def __init__(self, fn: Callable[[str], object]) -> None:
        raise NotImplementedError("EvalCache.__init__")

    def evaluate(self, code: str):
        # LLM 经常生成与已有程序完全相同的代码；评测一次可能要跑几分钟的模拟或编译，缓存直接省掉。
        # 真实系统会用代码哈希做 key，并考虑评测是否确定（有随机性的评测不能简单缓存）。
        raise NotImplementedError("EvalCache.evaluate")
