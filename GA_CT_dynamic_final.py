from __future__ import annotations
import random
import numpy as np

from sunshi_last_multiseed_revision import set_global_seed, link_delays
from fair_baseline_common import sample_pair
from dynamic_env_utils_final import build_dynamic_env, DEFAULT_FINAL_CFG, reset_episode_internal_flags
from GA_CT_fair import GACTPlanner


def _edge_delay_safe(env, u, v, df):
    if (u, v) not in getattr(env, "link_meta", {}):
        return float("inf"), float("inf"), float("inf")
    return link_delays(env, u, v, has_compute=False, data_factor=df)


def eval_ga_ct_dynamic_final(grid_size=15, episodes=100, eval_seed=2026,
                             pop_size=12, generations=10,
                             stale_planning=True, planning_lag=4,
                             planning_overhead=0.10, deadline=None):
    """GA-CT under dynamic satellite network.
    The plan is generated on a slightly stale snapshot, but delay is measured on the execution snapshot.
    `planning_overhead` is online search overhead, fair for real-time dynamic routing.
    """
    set_global_seed(eval_seed)
    if deadline is None:
        deadline = float(DEFAULT_FINAL_CFG.deadline_s)
    rng = random.Random(eval_seed)
    totals, props, txs, comps, hops = [], [], [], [], []
    success = 0
    reached_n = 0
    compute_rate = 0

    for ep in range(episodes):
        exec_env = build_dynamic_env(grid_size=grid_size, seed=eval_seed, episode_idx=ep)
        planning_idx = max(0, ep - int(planning_lag)) if stale_planning else ep
        plan_env = build_dynamic_env(grid_size=grid_size, seed=eval_seed, episode_idx=planning_idx)
        reset_episode_internal_flags(exec_env)
        reset_episode_internal_flags(plan_env)

        start, dest = sample_pair(exec_env, rng)
        planner = GACTPlanner(pop_size=pop_size, generations=generations, seed=eval_seed + ep)
        plan = planner.solve(plan_env, start, dest)
        path = plan.get("path", [])
        compute_node = int(plan.get("compute_node", -1))
        ok = bool(path and path[0] == start and path[-1] == dest)

        df = 1.0
        computed = False
        prop_s, tx_s, comp_s = 0.0, 0.0, 0.0
        if ok:
            for u, v in zip(path[:-1], path[1:]):
                if (not computed) and compute_node != -1 and u == compute_node and u < exec_env.num_sats:
                    comp_s += exec_env.compute_time_here(u, data_factor=df)
                    df *= float(exec_env.compression_ratio)
                    computed = True
                pr, tx, total = _edge_delay_safe(exec_env, u, v, df)
                if not np.isfinite(total):
                    ok = False
                    break
                prop_s += float(pr)
                tx_s += float(tx)

        if ok:
            reached_n += 1
            total_delay = prop_s + tx_s + comp_s + float(planning_overhead)
            if total_delay <= float(deadline):
                success += 1
            totals.append(total_delay)
            props.append(prop_s)
            txs.append(tx_s)
            comps.append(comp_s)
            hops.append(len(path) - 1)
            compute_rate += 1 if computed else 0

    return {
        "algorithm": "GA-CT",
        "episodes": int(episodes),
        "success_rate": float(success / max(1, episodes)),
        "reach_rate": float(reached_n / max(1, episodes)),
        "deadline_s": float(deadline),
        "avg_total": float(np.mean(totals)) if totals else float("nan"),
        "avg_prop": float(np.mean(props)) if props else float("nan"),
        "avg_tx": float(np.mean(txs)) if txs else float("nan"),
        "avg_comp": float(np.mean(comps)) if comps else float("nan"),
        "avg_hops": float(np.mean(hops)) if hops else float("nan"),
        "compute_rate": float(compute_rate / max(1, episodes)),
        "ga_pop_size": int(pop_size),
        "ga_generations": int(generations),
        "stale_planning": int(bool(stale_planning)),
        "planning_lag": int(planning_lag),
        "planning_overhead": float(planning_overhead),
        "main_delay": float(np.mean(totals)) if totals else float("nan"),
        "main_success_rate": float(success / max(1, episodes)),
    }

if __name__ == "__main__":
    print(eval_ga_ct_dynamic_final())
