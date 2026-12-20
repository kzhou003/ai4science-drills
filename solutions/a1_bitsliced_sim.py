"""A1 · 位切片可逆线路模拟与等价验证 — reference solution.

量子编译比赛（Google Quantum AI · Verifiable Quantum Circuit Compilation）要求线路在经典输入上
算对，并且把辅助比特还原成 0。kickmix 的 `Sim<b64>` 一次模拟 64 个输入：每个比特存成一个
64 位字，第 k 位是第 k 个样本里这个比特的值（bit-sliced，位切片）。这道题用 Python 大整数复刻
这个思路，再在上面搭一个和 `CircuitFuzzer` 同类的验证器。

线路是 op 列表，比特编号 0..n-1：
    ("X", t)            t ^= 1
    ("CX", c, t)        t ^= c
    ("CCX", a, b, t)    t ^= a & b          （Toffoli）
    ("SWAP", a, b)      交换 a、b
四种门都是自己的逆，所以逆线路 = 把 op 顺序倒过来。

规则（测试会检查）：
- 位切片状态是长度 n 的 int 列表，state[q] 的第 k 位 = 第 k 个样本中比特 q 的值。
- pack(xs, n)：样本 x 的第 q 位 = 比特 q 的初值；x 放不进 n 个比特时抛 ValueError。
  unpack(state, num_shots) 是它的逆。
- apply(ops, state, num_shots) 原地修改并返回 state。X 只翻转低 num_shots 位（不能产生负数或
  多出来的高位）。CCX 的目标与控制重合、或门名未知，抛 ValueError。
- inverse(ops) 返回逆线路（新列表，不修改输入）。
- verify：寄存器是比特下标列表，低位在前。对每个输入 x（按给定顺序）：in_reg 放 x，其余比特为 0；
  跑线路后依次检查
    1. out_reg 的值 == spec(x)         否则 kind "output"，got = out_reg 的值
    2. in_reg 仍然是 x                  否则 kind "input_changed"，got = in_reg 的值
    3. ancillas 全为 0                  否则 kind "dirty_ancilla"，got = ancillas 组成的整数
  返回按输入顺序第一个出错样本的 Counterexample(x, kind, got)（同一样本按 1→2→3 报第一个）；
  全对返回 None。
- 输入按 batch_size 个一组模拟（模仿 64 位字），结果必须与 batch_size 无关。
- equivalent(ops1, ops2, n, inputs)：跑 ops1 再跑 inverse(ops2)，状态回到输入即等价；
  返回第一个不等价的输入，全部等价返回 None。

API
    Counterexample(x, kind, got)                    given（NamedTuple）
    pack(xs, n) -> list[int]
    unpack(state, num_shots) -> list[int]
    apply(ops, state, num_shots) -> state
    inverse(ops) -> list
    verify(ops, n, in_reg, out_reg, ancillas, spec, inputs, batch_size=64) -> Counterexample | None
    equivalent(ops1, ops2, n, inputs, batch_size=64) -> int | None
"""
from __future__ import annotations

from typing import Callable, NamedTuple, Sequence


class Counterexample(NamedTuple):
    """验证失败的第一个样本：输入 x、哪类检查失败、读到的值。"""
    x: int
    kind: str
    got: int


def pack(xs: Sequence[int], n: int) -> list[int]:
    """样本整数 → 位切片状态：state[q] 的第 k 位 = xs[k] 的第 q 位。放不下抛 ValueError。"""
    # 这是一次比特矩阵转置（样本 × 比特 → 比特 × 样本）。kickmix 用 inplace_transpose_64x64
    # 做同样的事：模拟时按“比特”取一个字，一条按位指令就处理了 64 个样本。
    state = [0] * n
    for k, x in enumerate(xs):
        if x < 0 or x >> n:
            raise ValueError(f"input {x} does not fit in {n} qubits")
        for q in range(n):
            if (x >> q) & 1:
                state[q] |= 1 << k
    return state


def unpack(state: Sequence[int], num_shots: int) -> list[int]:
    """pack 的逆：返回每个样本的整数。"""
    out = [0] * num_shots
    for q, word in enumerate(state):
        for k in range(num_shots):
            if (word >> k) & 1:
                out[k] |= 1 << q
    return out


def apply(ops, state: list[int], num_shots: int) -> list[int]:
    """原地把线路作用在位切片状态上，返回同一个列表。"""
    # 每个门对所有样本同时生效：没有按样本的分支，只有整字运算——Stim / kickmix 快的根本原因。
    ones = (1 << num_shots) - 1
    for op in ops:
        name = op[0]
        if name == "X":
            # 不能写 ~state[t]：Python 的 ~ 得到负数（相当于无限多个 1），之后 unpack 或比较都会错。
            # 和“低 num_shots 位全 1”的掩码异或，等价于 C++ 里对固定宽度字取反。
            state[op[1]] ^= ones
        elif name == "CX":
            _, c, t = op
            state[t] ^= state[c]
        elif name == "CCX":
            _, a, b, t = op
            # 目标和控制重合就不是可逆门了（t ^= t & b 会丢信息），直接拒绝。
            if t == a or t == b:
                raise ValueError(f"CCX target overlaps a control: {op}")
            state[t] ^= state[a] & state[b]
        elif name == "SWAP":
            _, a, b = op
            state[a], state[b] = state[b], state[a]
        else:
            raise ValueError(f"unknown gate {name!r}")
    return state


def inverse(ops) -> list:
    """逆线路：所有门都自逆，所以倒序即可。返回新列表。"""
    # 若加入 S、T 这类非自逆门，就要逐个取逆再倒序；对经典可逆（Toffoli）线路，倒序足够。
    return list(reversed(list(ops)))


def _read(state: Sequence[int], reg: Sequence[int], num_shots: int) -> list[int]:
    """读出寄存器在每个样本里的值（reg 低位在前）。"""
    return unpack([state[q] for q in reg], num_shots)


def verify(ops, n: int, in_reg: Sequence[int], out_reg: Sequence[int], ancillas: Sequence[int],
           spec: Callable[[int], int], inputs: Sequence[int], batch_size: int = 64):
    """在 inputs 上验证线路，返回第一个 Counterexample 或 None（规则见模块 docstring）。"""
    inputs = list(inputs)
    for start in range(0, len(inputs), batch_size):
        xs = inputs[start:start + batch_size]
        # 先在“寄存器坐标”里 pack，再把每一位搬到它的物理比特上；其余比特保持 0。
        reg_words = pack(xs, len(in_reg))
        state = [0] * n
        for i, q in enumerate(in_reg):
            state[q] = reg_words[i]
        apply(ops, state, len(xs))
        outs = _read(state, out_reg, len(xs))
        ins = _read(state, in_reg, len(xs))
        ancs = _read(state, ancillas, len(xs))
        # 按样本顺序找第一个失败。input_changed / dirty_ancilla 在经典上看似无害，但在量子线路里
        # 残留的垃圾会和结果纠缠、破坏后续干涉，所以比赛的验证器同样判它错。
        for k, x in enumerate(xs):
            if outs[k] != spec(x):
                return Counterexample(x, "output", outs[k])
            if ins[k] != x:
                return Counterexample(x, "input_changed", ins[k])
            if ancs[k] != 0:
                return Counterexample(x, "dirty_ancilla", ancs[k])
    return None


def equivalent(ops1, ops2, n: int, inputs: Sequence[int], batch_size: int = 64):
    """ops1 · inverse(ops2) 是否在 inputs 上等于恒等；返回第一个反例输入或 None。"""
    # 一次正向 + 一次逆向，不需要知道两条线路“应该”算什么。编译器回归测试最常用的检查：
    # 优化前后的线路必须等价。注意它只在给定输入上成立——穷举小宽度、抽样大宽度。
    inputs = list(inputs)
    inv2 = inverse(ops2)
    for start in range(0, len(inputs), batch_size):
        xs = inputs[start:start + batch_size]
        state = pack(xs, n)
        apply(ops1, state, len(xs))
        apply(inv2, state, len(xs))
        back = unpack(state, len(xs))
        for k, x in enumerate(xs):
            if back[k] != x:
                return x
    return None
