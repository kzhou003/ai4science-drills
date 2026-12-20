"""A2 · 流式 reaction depth — your implementation (run ./check.sh a2).

容错量子计算里，Toffoli（CCX/CCZ）要消耗魔术态，而且很多修正要等测量结果“反应”回来才能继续。
reaction depth = 线路中最长的“必须串行等待”的链条长度，它决定线路的墙钟时间下限。
kickmix 的 `compute_reaction_depth` 只用三个数组跟踪每个比特的“深度”：
    x_depth[q]  要知道 q 上有没有比特翻转（X 错误/帧），最早在第几层
    z_depth[q]  要知道 q 上有没有相位翻转（Z 帧），最早在第几层
    c_depth[b]  经典比特 b 的值最早在第几层可用
Qualtran issue #1993 指出 `Circuit.reaction_depth()` 先把所有 op 物化成 vector 再算，
大线路会吃掉几 GB 内存；而算法本身只需要 O(比特数) 的状态，可以边读边算。

Op（given）：Op(kind, qubits, bit, cond)。cond 不为 None 表示“仅当经典比特 cond 为 1 时执行”。
本题支持的门（与 kickmix 顶层、无 PUSH_CONDITION 时的语义一致）。设 d = c_depth[cond]（无条件时 d = 0）：
    X q         x[q] = max(x[q], d)
    Z q         z[q] = max(z[q], d)
    CX c t      x[t] = max(x[t], d, x[c]);  z[c] = max(z[c], d, z[t])
    CZ a b      z[a] = max(z[a], d, x[b]);  z[b] = max(z[b], d, x[a])
    CCX a b t   x[t] = max(x[t], d+1, x[a]+1, x[b]+1)
                z[a] = max(z[a], d+1, z[t]+1, x[b]+1)
                z[b] = max(z[b], d+1, z[t]+1, x[a]+1)
    CCZ a b c   对三个比特中的每一个 q（另外两个为 p、r）：z[q] = max(z[q], d+1, x[p]+1, x[r]+1)
    HMR q b     无条件：c[b] = z[q] + 1，然后 x[q] = z[q] = 0（测量并重置）
                有条件：c[b] = max(c[b], d, z[q]+1)；x[q] = max(x[q], d)；z[q] = max(z[q], d)
    R q         无条件：x[q] = z[q] = 0；有条件：x[q] = max(x[q], d)
- 每个门内按上表的行顺序原地更新即可：对这些门，后面的行不会读到前面的行刚写的项。
- reaction depth = 处理完所有 op 后 x、z、c 三个数组里的最大值（空线路为 0）。
- toffolis = CCX 与 CCZ 的个数。
- cost_summary 只能遍历 ops 一次（它可能是只能迭代一次的生成器），状态只能是 O(比特数)。
- 未知门抛 ValueError。

API
    Op(kind, qubits, bit, cond)                          given（NamedTuple）
    parse(text) -> list[Op]                              given：解析 "CCX q0 q1 q2" / "HMR q0 b0" / "X q1 if b0"
    reaction_depth(ops, num_qubits, num_bits) -> int
    cost_summary(ops, num_qubits, num_bits) -> {"toffolis": int, "reaction_depth": int}
"""
from __future__ import annotations

from typing import Iterable, NamedTuple, Optional


class Op(NamedTuple):
    """一条指令：门名、量子比特下标元组、经典目标比特（HMR 用）、条件比特（None 表示无条件）。"""
    kind: str
    qubits: tuple
    bit: Optional[int] = None
    cond: Optional[int] = None


def parse(text: str) -> list[Op]:
    """解析 kickmix 风格的文本，每行一条：`CCX q0 q1 q2`、`HMR q0 b0`、`X q1 if b0`。空行忽略。"""
    ops = []
    for line in text.strip().splitlines():
        toks = line.split()
        if not toks:
            continue
        cond = None
        if "if" in toks:
            i = toks.index("if")
            cond = int(toks[i + 1][1:])
            toks = toks[:i]
        kind, args = toks[0], toks[1:]
        qubits = tuple(int(a[1:]) for a in args if a.startswith("q"))
        bits = [int(a[1:]) for a in args if a.startswith("b")]
        ops.append(Op(kind, qubits, bits[0] if bits else None, cond))
    return ops




def reaction_depth(ops: Iterable[Op], num_qubits: int, num_bits: int) -> int:
    """边读边算的 reaction depth。"""
    raise NotImplementedError("reaction_depth")


def cost_summary(ops: Iterable[Op], num_qubits: int, num_bits: int) -> dict:
    """一次遍历同时得到 Toffoli 数和 reaction depth。"""
    raise NotImplementedError("cost_summary")
