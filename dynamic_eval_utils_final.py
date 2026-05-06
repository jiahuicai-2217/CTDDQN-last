"""
Deadline-aware evaluation helpers for the final dynamic LEO routing experiments.
Success is defined as: reached destination AND total end-to-end delay <= deadline.
This avoids unrealistic 100% success in a highly connected grid and matches QoS/SLA evaluation.
"""
from __future__ import annotations
import random
import numpy as np

from sunshi_last_multiseed_revision import link_delays
from fair_baseline_common import sample_pair, _valid_actions
from dynamic_env_utils_final import build_dynamic_env, reset_episode_internal_flags, DEFAULT_FINAL_CFG


def evaluate_agent_deadline(agent, action_fn, grid_size=15, episodes=100, eval_seed=2026,
                            max_steps=120, deadline=None, dynamic_per_episode=True,
                            name='ALG'):
    if deadline is None:
        deadline = float(DEFAULT_FINAL_CFG.deadline_s)
    rng = random.Random(eval_seed)
    totals, props, txs, comps, hops = [], [], [], [], []
    reach_flags, success_flags, compute_flags = [], [], []

    for ep in range(int(episodes)):
        episode_idx = ep if dynamic_per_episode else 0
        env = build_dynamic_env(grid_size=grid_size, seed=eval_seed, episode_idx=episode_idx)
        reset_episode_internal_flags(env)
        start, dest = sample_pair(env, rng)
        cur = start
        visited = {start}
        has_compute = False
        compute_node = None
        data_factor = 1.0
        state = env.get_state(cur, dest, visited, 0, has_compute=has_compute, data_factor=data_factor)
        prop_s = tx_s = comp_s = 0.0
        computed = False
        reached = False

        for step in range(int(max_steps)):
            prev2 = getattr(env, '_prev2_node', None)
            valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)
            action = action_fn(agent, env, state, valid, cur, dest, has_compute, data_factor)
            old_node, old_has, old_df = cur, has_compute, data_factor
            (next_state, reward, done, cur, visited,
             has_compute, compute_node, comp_lat_step, link_lat_step, data_factor) = env.step(
                cur, int(action), dest, visited, step,
                has_compute=has_compute, compute_node=compute_node, data_factor=data_factor
            )
            if (old_node, cur) in env.link_meta and cur != old_node:
                pr, tx, _ = link_delays(env, old_node, cur, old_has, old_df)
                prop_s += float(pr)
                tx_s += float(tx)
            if comp_lat_step > 0 and has_compute:
                comp_s += float(comp_lat_step)
                computed = True
            state = next_state
            if done:
                reached = (cur == dest)
                break
        total = prop_s + tx_s + comp_s
        success = bool(reached and total <= float(deadline))
        reach_flags.append(1 if reached else 0)
        success_flags.append(1 if success else 0)
        compute_flags.append(1 if computed else 0)
        if reached:
            totals.append(total)
            props.append(prop_s)
            txs.append(tx_s)
            comps.append(comp_s)
            hops.append(step + 1)

    return {
        'algorithm': name,
        'episodes': int(episodes),
        'success_rate': float(np.mean(success_flags)) if success_flags else 0.0,
        'reach_rate': float(np.mean(reach_flags)) if reach_flags else 0.0,
        'deadline_s': float(deadline),
        'avg_total': float(np.mean(totals)) if totals else float('nan'),
        'avg_prop': float(np.mean(props)) if props else float('nan'),
        'avg_tx': float(np.mean(txs)) if txs else float('nan'),
        'avg_comp': float(np.mean(comps)) if comps else float('nan'),
        'avg_hops': float(np.mean(hops)) if hops else float('nan'),
        'compute_rate': float(np.mean(compute_flags)) if compute_flags else 0.0,
        'main_delay': float(np.mean(totals)) if totals else float('nan'),
        'main_success_rate': float(np.mean(success_flags)) if success_flags else 0.0,
    }
