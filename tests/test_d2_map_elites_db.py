import random

from drill import load

m = load("d2_map_elites_db")

RANGES = {"length": (0, 100), "speed": (0.0, 1.0)}


def P(pid, score, length=10, speed=0.5, parent=None, code=None):
    return m.Program(pid, code if code is not None else f"code-{pid}", score,
                     {"length": length, "speed": speed}, parent_id=parent)


def db(n_islands=1, bins=4, interval=2, rate=0.5):
    return m.ProgramDB(n_islands, RANGES, bins, interval, rate)


def test_cell_bins_each_dimension_and_clamps_out_of_range_values():
    d = db()
    assert d.cell({"length": 0, "speed": 0.0}) == (0, 0)
    assert d.cell({"length": 49, "speed": 0.5}) == (1, 2)
    assert d.cell({"length": 100, "speed": 1.0}) == (3, 3)
    assert d.cell({"length": 250, "speed": -3}) == (3, 0)


def test_better_ranks_failed_evaluations_last_and_keeps_incumbent_on_ties():
    d = db()
    assert d.better(P("a", -5.0), P("b", None))
    assert not d.better(P("a", None), P("b", -5.0))
    assert not d.better(P("a", 1.0), P("b", 1.0))
    assert not d.better(P("a", None), P("b", None))


def test_same_cell_keeps_only_the_better_program():
    d = db()
    assert d.add(P("a", 1.0)) == 0
    assert d.add(P("b", 0.5)) is None              # worse: rejected, not stored
    assert d.get("b") is None
    assert d.add(P("c", 2.0)) == 0                 # better: replaces a
    assert d.get("a") is None
    assert d.island_members(0) == ["c"]


def test_different_cells_coexist_even_if_worse():
    d = db()
    d.add(P("fast", 1.0, speed=0.9))
    d.add(P("short", 0.1, length=5, speed=0.1))
    assert d.island_members(0) == ["fast", "short"]
    assert d.best().id == "fast"


def test_children_inherit_the_parent_island():
    d = db(n_islands=3)
    d.current_island = 2
    d.add(P("root", 1.0))
    d.current_island = 0
    assert d.add(P("child", 0.5, length=80, parent="root")) == 2
    assert d.add(P("orphan", 0.5, length=80, parent="missing")) == 0


def test_best_is_none_when_everything_failed_and_ties_prefer_earlier():
    d = db()
    assert d.best() is None
    d.add(P("x", None))
    assert d.best() is None
    d.add(P("y", 3.0, length=60))
    d.add(P("z", 3.0, length=90))
    assert d.best().id == "y"


def test_should_migrate_counts_generations_since_last_migration():
    d = db(n_islands=2, interval=2)
    assert not d.should_migrate()
    d.end_generation(0)
    assert not d.should_migrate()
    d.end_generation(0)
    assert d.should_migrate()
    d.migrate()
    assert not d.should_migrate()


def test_migration_copies_top_programs_to_ring_neighbours_and_can_displace_natives():
    d = db(n_islands=3, rate=0.5)
    d.add(P("a", 5.0, length=10), target_island=0)
    d.add(P("b", 1.0, length=60), target_island=0)
    d.add(P("c", 2.0, length=10), target_island=1)
    d.migrate()
    # plan: island 0 sends a -> {1, 2}; island 1 sends c -> {2, 0}.
    # a@1 lands in c's cell on island 1 and is better, so c is replaced; c's own moves are skipped.
    assert d.island_members(0) == ["a", "b"]
    assert d.island_members(1) == ["a@1"]
    assert d.island_members(2) == ["a@2"]
    assert d.get("a@1").migrant and d.get("a@1").parent_id == "a"
    assert d.get("c") is None


def test_migrant_copies_are_never_migrated_again_and_duplicates_are_skipped():
    d = db(n_islands=3, rate=0.5)
    d.add(P("a", 5.0, length=10), target_island=0)
    d.add(P("b", 1.0, length=60), target_island=0)
    d.add(P("c", 2.0, length=10), target_island=1)
    d.migrate()
    d.migrate()
    assert d.island_members(1) == ["a@1"]
    assert d.island_members(2) == ["a@2"]


def test_two_islands_send_once_and_skip_identical_code():
    d = db(n_islands=2)
    d.add(P("a", 5.0), target_island=0)
    d.add(P("dup", 1.0, length=60, code="code-a"), target_island=1)
    d.migrate()
    assert d.island_members(0) == ["a"]
    assert d.island_members(1) == ["dup"]


def test_single_island_migration_is_a_no_op():
    d = db(n_islands=1)
    d.add(P("a", 1.0))
    d.migrate()
    assert d.island_members(0) == ["a"]


def test_eval_cache_calls_the_evaluator_once_per_distinct_code():
    seen = []
    cache = m.EvalCache(lambda code: seen.append(code) or len(code))
    assert cache.evaluate("abc") == 3
    assert cache.evaluate("abc") == 3
    assert cache.evaluate("abcd") == 4
    assert cache.calls == 2 and seen == ["abc", "abcd"]


def test_grid_invariants_over_a_long_random_search():
    rng = random.Random(12)
    d = db(n_islands=4, bins=5, interval=3, rate=0.3)
    cache = m.EvalCache(lambda code: (sum(map(ord, code)) * 37 % 1000) / 10.0)
    ids = []
    for step in range(600):
        parent = rng.choice(ids) if ids and rng.random() < 0.8 else None
        if parent is not None and d.get(parent) is None:
            parent = None
        code = f"prog{rng.randrange(300)}"
        prog = P(f"p{step}", cache.evaluate(code), rng.uniform(0, 120), rng.uniform(-0.2, 1.2),
                 parent=parent, code=code)
        if d.add(prog) is not None:
            ids.append(prog.id)
        d.current_island = step % 4
        d.end_generation(step % 4)
        if d.should_migrate():
            d.migrate()
    assert cache.calls <= 300
    for i in range(4):
        members = [d.get(pid) for pid in d.island_members(i)]
        cells = [d.cell(p.features) for p in members]
        assert len(cells) == len(set(cells))          # one program per cell per island
        assert len(members) <= 5 * 5
    best = d.best()
    assert all(p.score is None or p.score <= best.score for p in d.programs.values())
