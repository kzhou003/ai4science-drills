import random

import pytest

from drill import load

m = load("a2_reaction_depth")


def rd(text, nq=10, nb=4):
    return m.reaction_depth(m.parse(text), nq, nb)


# Expected values below are copied from kickmix's own test
# (kickmix/src/kickmix/circuit/circuit.test.cc, TEST(circuit, reaction_depth)).

def test_empty_and_clifford_only_circuits_have_depth_zero():
    assert rd("") == 0
    assert rd("X q0") == 0
    assert rd("CX q0 q1") == 0


def test_a_single_toffoli_or_measurement_has_depth_one():
    assert rd("CCX q0 q1 q2") == 1
    assert rd("HMR q0 b0") == 1


def test_classically_controlled_clifford_does_not_add_a_layer():
    assert rd("HMR q0 b0\nX q1 if b0") == 1
    assert rd("HMR q0 b0\nHMR q1 b1\nX q2 if b0\nX q2 if b1") == 1


def test_x_feedforward_before_x_basis_measurement_does_not_chain():
    assert rd("HMR q0 b0\nX q1 if b0\nHMR q1 b1\nX q2 if b1") == 1


def test_z_feedforward_before_x_basis_measurement_chains():
    assert rd("HMR q0 b0\nZ q1 if b0\nHMR q1 b1\nX q2 if b1") == 2


def test_toffolis_on_a_shared_target_run_in_parallel():
    assert rd("CCX q0 q1 q2\nCCX q4 q3 q2") == 1


def test_toffoli_reading_a_previous_target_chains_in_both_orders():
    assert rd("CCX q0 q1 q2\nCCX q2 q3 q4") == 2
    assert rd("CCX q2 q3 q4\nCCX q0 q1 q2") == 2


def test_repeating_a_two_layer_pattern_does_not_grow_depth():
    assert rd("CCX q0 q1 q2\nCCX q2 q3 q4\n" * 4) == 2


def test_ccz_twice_on_the_same_qubits_stays_at_one():
    assert rd("CCZ q0 q1 q2\nCCZ q0 q1 q2") == 1


def test_measurement_based_uncompute_example_from_kickmix():
    text = """
        CX q7 q3
        R q8
        CCX q0 q4 q8
        CX q8 q5
        CX q8 q1
        R q9
        CCX q1 q5 q9
        CX q9 q8
        CX q8 q6
        CX q8 q2
        CX q8 q3
        CCX q2 q6 q3
        CX q8 q6
        CX q6 q2
        CX q9 q8
        HMR q9 b0
        CZ q1 q5 if b0
        CX q8 q5
        CX q5 q1
        HMR q8 b0
        CZ q0 q4 if b0
        CX q4 q0
    """
    assert rd(text) == 5


def test_unconditional_reset_clears_depth_but_conditional_reset_does_not():
    assert rd("CCX q0 q1 q2\nR q2\nCCX q2 q3 q4") == 1
    assert rd("HMR q5 b0\nCCX q0 q1 q2\nR q2 if b0\nCCX q2 q3 q4") == 2


def test_unknown_gate_is_rejected():
    with pytest.raises(ValueError):
        m.reaction_depth([m.Op("H", (0,))], 1, 0)


def test_cost_summary_counts_toffolis_and_depth_in_one_pass_over_a_generator():
    ops = m.parse("CCX q0 q1 q2\nCCX q2 q3 q4\nCCZ q0 q1 q4\nCX q0 q1")
    once = (op for op in ops)          # a generator can only be iterated once
    assert m.cost_summary(once, 5, 0) == {"toffolis": 3, "reaction_depth": 3}


def test_streams_a_long_generated_circuit():
    # 200k ops generated on the fly: a materialising implementation still passes, a
    # two-pass one does not (the generator is exhausted after the first pass).
    def gen():
        rng = random.Random(3)
        for _ in range(200_000):
            a, b, t = rng.sample(range(16), 3)
            yield m.Op("CCX" if rng.random() < 0.1 else "CX", (a, b, t) if rng.random() < 0.1 else (a, t))
    out = m.cost_summary(_fix(gen()), 16, 0)
    assert out["toffolis"] > 0
    assert out["reaction_depth"] == m.reaction_depth(_fix(gen()), 16, 0)


def _fix(it):
    # keep arity consistent with the kind
    for op in it:
        if op.kind == "CCX" and len(op.qubits) == 2:
            yield m.Op("CX", op.qubits)
        elif op.kind == "CX" and len(op.qubits) == 3:
            yield m.Op("CX", op.qubits[:2])
        else:
            yield op
