import random

import pytest

from drill import load

m = load("a1_bitsliced_sim")

# in_reg = [a, b, c] on qubits 0,1,2; out on qubit 3; ancilla on qubit 4.
# spec: out = (a AND b) XOR c
IN, OUT, ANC, N = [0, 1, 2], [3], [4], 5


def spec(x):
    a, b, c = x & 1, (x >> 1) & 1, (x >> 2) & 1
    return (a & b) ^ c


GOOD = [("CCX", 0, 1, 4), ("CX", 4, 3), ("CX", 2, 3), ("CCX", 0, 1, 4)]


def naive(ops, x, n):
    bits = [(x >> q) & 1 for q in range(n)]
    for op in ops:
        if op[0] == "X":
            bits[op[1]] ^= 1
        elif op[0] == "CX":
            bits[op[2]] ^= bits[op[1]]
        elif op[0] == "CCX":
            bits[op[3]] ^= bits[op[1]] & bits[op[2]]
        elif op[0] == "SWAP":
            bits[op[1]], bits[op[2]] = bits[op[2]], bits[op[1]]
    return sum(b << q for q, b in enumerate(bits))


def test_pack_puts_sample_k_in_bit_k_of_every_qubit_word():
    state = m.pack([0b01, 0b10, 0b11], 2)
    assert state == [0b101, 0b110]


def test_pack_and_unpack_round_trip():
    rng = random.Random(1)
    xs = [rng.randrange(1 << 9) for _ in range(77)]
    assert m.unpack(m.pack(xs, 9), len(xs)) == xs


def test_pack_rejects_inputs_that_do_not_fit():
    with pytest.raises(ValueError):
        m.pack([4], 2)


def test_x_flips_only_the_live_shots():
    state = m.apply([("X", 0)], m.pack([0, 1, 0], 1), 3)
    assert state == [0b101]
    assert m.unpack(state, 3) == [1, 0, 1]


def test_ccx_with_target_equal_to_control_is_rejected():
    with pytest.raises(ValueError):
        m.apply([("CCX", 0, 1, 1)], [0, 0], 1)


def test_unknown_gate_is_rejected():
    with pytest.raises(ValueError):
        m.apply([("H", 0)], [0], 1)


def test_inverse_reverses_without_mutating_the_input():
    ops = [("X", 0), ("CX", 0, 1), ("CCX", 0, 1, 2)]
    copy = list(ops)
    inv = m.inverse(ops)
    assert inv == list(reversed(copy))
    assert ops == copy


def test_correct_circuit_verifies_on_all_inputs():
    assert m.verify(GOOD, N, IN, OUT, ANC, spec, range(8)) is None


def test_missing_uncompute_is_reported_as_dirty_ancilla():
    ops = GOOD[:-1]
    assert m.verify(ops, N, IN, OUT, ANC, spec, range(8)) == m.Counterexample(3, "dirty_ancilla", 1)


def test_modified_input_register_is_reported():
    ops = GOOD + [("X", 2)]
    assert m.verify(ops, N, IN, OUT, ANC, spec, range(8)) == m.Counterexample(0, "input_changed", 4)


def test_wrong_output_reports_first_failing_input_in_order():
    ops = [g for g in GOOD if g != ("CX", 2, 3)]
    assert m.verify(ops, N, IN, OUT, ANC, spec, range(8)) == m.Counterexample(4, "output", 0)
    # the order of `inputs` decides which counterexample comes first
    assert m.verify(ops, N, IN, OUT, ANC, spec, [7, 5, 4]) == m.Counterexample(7, "output", 1)


def test_output_error_takes_priority_over_dirty_ancilla_in_the_same_sample():
    ops = [("CCX", 0, 1, 4)]
    assert m.verify(ops, N, IN, OUT, ANC, spec, range(8)) == m.Counterexample(3, "output", 0)


def test_result_does_not_depend_on_batch_size():
    ops = GOOD[:-1]
    results = {m.verify(ops, N, IN, OUT, ANC, spec, range(8), batch_size=b) for b in (1, 3, 64)}
    assert results == {m.Counterexample(3, "dirty_ancilla", 1)}


def test_registers_can_live_on_any_physical_qubits():
    # same circuit, but a,b,c live on qubits 4,2,0 and out/ancilla on 1/3
    remap = {0: 4, 1: 2, 2: 0, 3: 1, 4: 3}
    ops = [tuple([g[0]] + [remap[q] for q in g[1:]]) for g in GOOD]
    assert m.verify(ops, N, [4, 2, 0], [1], [3], spec, range(8)) is None


def test_equivalent_circuits_have_no_counterexample():
    reordered = [("CX", 2, 3), ("CCX", 0, 1, 4), ("CX", 4, 3), ("CCX", 0, 1, 4)]
    assert m.equivalent(GOOD, reordered, N, range(32)) is None


def test_non_equivalent_circuits_return_first_differing_input():
    broken = [g for g in GOOD if g != ("CX", 2, 3)]
    assert m.equivalent(GOOD, broken, N, range(32)) == 4


def test_bitsliced_simulation_matches_a_naive_one_on_a_long_random_circuit():
    rng = random.Random(7)
    n = 12
    ops = []
    for _ in range(300):
        kind = rng.choice(["X", "CX", "CCX", "SWAP"])
        qs = rng.sample(range(n), {"X": 1, "CX": 2, "CCX": 3, "SWAP": 2}[kind])
        ops.append((kind, *qs))
    xs = [rng.randrange(1 << n) for _ in range(500)]
    got = []
    for start in range(0, len(xs), 64):
        batch = xs[start:start + 64]
        got += m.unpack(m.apply(ops, m.pack(batch, n), len(batch)), len(batch))
    assert got == [naive(ops, x, n) for x in xs]
    # a circuit followed by its inverse is the identity
    assert m.equivalent(ops + m.inverse(ops), [], n, xs) is None
