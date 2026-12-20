"""A2 · 流式 reaction depth — reference solution.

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


def _step(x: list, z: list, c: list, op: Op) -> None:
    """按上表更新三个深度数组（O(比特数) 的全部状态）。"""
    d = c[op.cond] if op.cond is not None else 0
    k, q = op.kind, op.qubits
    if k == "X":
        x[q[0]] = max(x[q[0]], d)
    elif k == "Z":
        z[q[0]] = max(z[q[0]], d)
    elif k == "CX":
        ctl, t = q
        # CX 把控制位上的 X 帧传播到目标位，把目标位上的 Z 帧传播回控制位：
        # 帧传播是 Clifford 门，经典处理器可以“顺手”做，不需要额外等一层。
        x[t] = max(x[t], d, x[ctl])
        z[ctl] = max(z[ctl], d, z[t])
    elif k == "CZ":
        a, b = q
        z[a] = max(z[a], d, x[b])
        z[b] = max(z[b], d, x[a])
    elif k == "CCX":
        a, b, t = q
        # Toffoli 不是 Clifford：要知道控制位上的 X 帧才能决定怎么做修正，所以 +1 层。
        # 这三行都先读后写互不冲突：写 x[t] 后，后两行读的是 z[t]、x[a]、x[b]。
        x[t] = max(x[t], d + 1, x[a] + 1, x[b] + 1)
        z[a] = max(z[a], d + 1, z[t] + 1, x[b] + 1)
        z[b] = max(z[b], d + 1, z[t] + 1, x[a] + 1)
    elif k == "CCZ":
        a, b, t = q
        # 读的都是 x，写的都是 z，所以顺序无关。
        z[t] = max(z[t], d + 1, x[a] + 1, x[b] + 1)
        z[a] = max(z[a], d + 1, x[t] + 1, x[b] + 1)
        z[b] = max(z[b], d + 1, x[t] + 1, x[a] + 1)
    elif k == "HMR":
        qq, bit = q[0], op.bit
        if op.cond is None:
            # X 基测量的结果取决于 Z 帧：测量结果在 z[q]+1 层可用；测量后比特被重置，帧清零。
            # 这条“清零”只有无条件时才成立——有条件时可能没执行，只能取 max（保守）。
            c[bit] = z[qq] + 1
            x[qq] = 0
            z[qq] = 0
        else:
            c[bit] = max(c[bit], d, z[qq] + 1)
            x[qq] = max(x[qq], d)
            z[qq] = max(z[qq], d)
    elif k == "R":
        qq = q[0]
        if op.cond is None:
            x[qq] = 0
            z[qq] = 0
        else:
            x[qq] = max(x[qq], d)
    else:
        raise ValueError(f"operation type not handled in reaction_depth: {k}")


def reaction_depth(ops: Iterable[Op], num_qubits: int, num_bits: int) -> int:
    """边读边算的 reaction depth。"""
    x, z, c = [0] * num_qubits, [0] * num_qubits, [0] * num_bits
    for op in ops:            # 只遍历一次，不保存 op：内存是 O(比特数)，与线路长度无关
        _step(x, z, c, op)
    return max([0, *x, *z, *c])


def cost_summary(ops: Iterable[Op], num_qubits: int, num_bits: int) -> dict:
    """一次遍历同时得到 Toffoli 数和 reaction depth。"""
    # 比赛的评分同时看 Toffoli 数（和比特数），评测器若对每个指标各遍历一次，就要么物化、要么
    # 重新生成线路。把所有“流式指标”合进一个循环是常见做法。
    x, z, c = [0] * num_qubits, [0] * num_qubits, [0] * num_bits
    toffolis = 0
    for op in ops:
        if op.kind in ("CCX", "CCZ"):
            toffolis += 1
        _step(x, z, c, op)
    return {"toffolis": toffolis, "reaction_depth": max([0, *x, *z, *c])}
