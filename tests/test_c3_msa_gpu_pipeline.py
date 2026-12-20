import random

from drill import load

m = load("c3_msa_gpu_pipeline")

J = [m.Job("j1", "A", 30, 10), m.Job("j2", "B", 20, 10), m.Job("j3", "A", 30, 10),
     m.Job("j4", "C", 40, 10), m.Job("j5", "B", 20, 10), m.Job("j6", "D", 10, 10)]


def test_coupled_runs_everything_serially_and_recomputes_msas():
    r = m.coupled(J)
    assert r.makespan == 210
    assert r.finish["j1"] == 40 and r.finish["j6"] == 210
    assert r.msa_runs == 6
    assert r.gpu_busy == 60 and r.gpu_node_time == 210


def test_decoupled_pipelines_msa_and_inference():
    r = m.decoupled(J, n_cpu=2)
    assert r.finish == {"j1": 40, "j2": 50, "j3": 60, "j4": 70, "j5": 80, "j6": 90}
    assert r.makespan == 90
    assert r.msa_runs == 4                        # A and B computed once each


def test_cache_hit_waits_for_the_in_flight_msa_of_the_same_sequence():
    jobs = [m.Job("x", "S", 50, 1), m.Job("y", "S", 50, 1)]
    r = m.decoupled(jobs, n_cpu=2)
    assert r.msa_runs == 1
    assert r.finish == {"x": 51, "y": 52}         # y is ready at 50, not at 0


def test_without_cache_identical_sequences_are_recomputed():
    r = m.decoupled(J, n_cpu=2, cache=False)
    assert r.msa_runs == 6
    assert r.makespan == 100


def test_cpu_workers_take_the_earliest_free_lowest_index_first():
    jobs = [m.Job("a", "1", 10, 1), m.Job("b", "2", 10, 1), m.Job("c", "3", 10, 1)]
    r = m.decoupled(jobs, n_cpu=2)
    # a -> w0 [0,10], b -> w1 [0,10], c -> w0 [10,20]
    assert r.finish == {"a": 11, "b": 12, "c": 21}


def test_precompute_is_slower_end_to_end_but_holds_the_gpu_for_less_time():
    r = m.precompute(J, n_cpu=2)
    assert r.makespan == 120
    assert r.gpu_node_time == 60                  # MSAs finish at 60; GPU needed only afterwards
    assert r.finish["j1"] == 70


def test_gpu_bound_workload_gains_little_from_decoupling():
    jobs = [m.Job(f"g{k}", f"k{k}", 5, 50) for k in range(6)]
    assert m.coupled(jobs).makespan == 330
    assert m.decoupled(jobs, n_cpu=1).makespan == 305     # only the first MSA is exposed


def test_empty_job_list():
    for r in (m.coupled([]), m.decoupled([], 2), m.precompute([], 2)):
        assert r.makespan == 0 and r.msa_runs == 0 and r.finish == {}


def test_invariants_on_a_random_workload():
    rng = random.Random(6)
    jobs = [m.Job(f"j{k}", f"s{rng.randrange(20)}", rng.randint(5, 60), rng.randint(5, 30))
            for k in range(80)]
    c, d, p = m.coupled(jobs), m.decoupled(jobs, 4), m.precompute(jobs, 4)
    total_gpu = sum(j.gpu_time for j in jobs)
    for r in (c, d, p):
        assert r.makespan >= total_gpu
        assert r.gpu_busy == total_gpu
    assert d.makespan <= c.makespan
    assert d.makespan <= p.makespan
    assert p.gpu_node_time == total_gpu           # no GPU idle time once phase 2 starts
    assert d.msa_runs == len({j.key for j in jobs})
    # GPU order follows submission order
    fin = [d.finish[j.id] for j in jobs]
    assert fin == sorted(fin)
