import random
import heapq
from typing import Callable, List, Optional

import numpy as np
import torch

from sunshi_last_multiseed_revision import (
    FixedGridSatelliteNetwork,
    _valid_actions,
    link_delays,
    set_global_seed,
)

INF = 1e30
DEFAULT_GRID_SIZE = 10
DEFAULT_TRAIN_EPISODES = 3000
DEFAULT_EVAL_EPISODES = 100
DEFAULT_MAX_STEPS = 150


def sample_pair(env: FixedGridSatelliteNetwork, rng: random.Random):
    r = rng.random()
    if r < 0.5:
        g1 = rng.randint(0, env.num_ground - 1)
        g2 = rng.randint(0, env.num_ground - 1)
        while g2 == g1 and env.num_ground > 1:
            g2 = rng.randint(0, env.num_ground - 1)
        start, dest = env.num_sats + g1, env.num_sats + g2
    elif r < 0.75:
        start = rng.randint(0, env.num_sats - 1)
        g2 = rng.randint(0, env.num_ground - 1)
        dest = env.num_sats + g2
    else:
        g1 = rng.randint(0, env.num_ground - 1)
        start, dest = env.num_sats + g1, rng.randint(0, env.num_sats - 1)
    return start, dest


def reset_runtime_flags(env: FixedGridSatelliteNetwork):
    env._pending_compute_target = None
    env._pending_compute_saving = 0.0
    env._prev_node = None
    env._prev2_node = None


def set_uniform_capacity(env: FixedGridSatelliteNetwork, cap: float):
    env.capacity_high = float(cap)
    env.capacity_low = float(cap)
    env.compute_capacity[:env.num_sats] = float(cap)


def dijkstra_path(env: FixedGridSatelliteNetwork, src: int, dst: int, data_factor: float, cache: Optional[dict] = None):
    if cache is None:
        cache = {}
    key = (src, dst, float(data_factor))
    if key in cache:
        return cache[key]
    if src == dst:
        cache[key] = (0.0, [src])
        return cache[key]

    n = env.total_nodes
    dist = [INF] * n
    prev = [-1] * n
    dist[src] = 0.0
    pq = [(0.0, src)]

    while pq:
        d, u = heapq.heappop(pq)
        if d != dist[u]:
            continue
        if u == dst:
            break
        for v in env.adjacency.get(u, []):
            if (u, v) not in env.link_meta:
                continue
            _, _, total = link_delays(env, u, v, has_compute=False, data_factor=data_factor)
            if not np.isfinite(total) or total <= 0:
                continue
            nd = d + float(total)
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))

    if not np.isfinite(dist[dst]) or dist[dst] >= INF:
        cache[key] = (INF, [src])
        return cache[key]

    path = []
    cur = dst
    while cur != -1:
        path.append(cur)
        if cur == src:
            break
        cur = prev[cur]
    path.reverse()

    if not path or path[0] != src:
        cache[key] = (INF, [src])
    else:
        cache[key] = (float(dist[dst]), path)
    return cache[key]


def concat_paths(paths: List[List[int]]):
    out = []
    for p in paths:
        if not p:
            continue
        if not out:
            out.extend(p)
        else:
            out.extend(p[1:] if out[-1] == p[0] else p)
    return out


def run_sequential_episode(
    env: FixedGridSatelliteNetwork,
    start: int,
    dest: int,
    select_action_fn: Callable[[np.ndarray, List[int], int, int, bool, float], int],
    max_steps: int = DEFAULT_MAX_STEPS,
):
    reset_runtime_flags(env)
    current_node = start
    visited_nodes = {start}
    has_compute = False
    compute_node = None
    data_factor = 1.0
    state = env.get_state(current_node, dest, visited_nodes, 0, has_compute=has_compute, data_factor=data_factor)

    prop_latency_sum = 0.0
    tx_latency_sum = 0.0
    comp_latency_sum = 0.0
    steps = 0

    while steps < max_steps and current_node != dest:
        prev2 = getattr(env, '_prev2_node', None)
        valid = _valid_actions(env, current_node, has_compute, data_factor, prev2=prev2)
        action = int(select_action_fn(state, valid, current_node, dest, has_compute, data_factor))

        old_node = current_node
        old_has = has_compute
        old_df = data_factor

        (next_state, reward, done, current_node, visited_nodes,
         has_compute, compute_node, comp_lat_step, link_lat_step, data_factor) = env.step(
            old_node, action, dest, visited_nodes, steps,
            has_compute=old_has, compute_node=compute_node, data_factor=old_df
        )

        if (old_node, current_node) in env.link_meta and current_node != old_node:
            prop_s, tx_s, _ = link_delays(env, old_node, current_node, old_has, old_df)
            prop_latency_sum += prop_s
            tx_latency_sum += tx_s
        if comp_lat_step > 0 and has_compute:
            comp_latency_sum += comp_lat_step

        state = next_state
        steps += 1
        if done:
            break

    success = (current_node == dest)
    total = prop_latency_sum + tx_latency_sum + comp_latency_sum if success else float('inf')
    return {
        'success': success,
        'total': float(total),
        'prop': float(prop_latency_sum),
        'tx': float(tx_latency_sum),
        'comp': float(comp_latency_sum),
        'steps': int(steps),
        'computed': bool(comp_latency_sum > 0),
    }


def evaluate_sequential_policy(
    env: FixedGridSatelliteNetwork,
    select_action_fn: Callable[[np.ndarray, List[int], int, int, bool, float], int],
    episodes: int = DEFAULT_EVAL_EPISODES,
    eval_seed: int = 2026,
    max_steps: int = DEFAULT_MAX_STEPS,
):
    set_global_seed(eval_seed)
    rng = random.Random(eval_seed)
    totals, props, txs, comps, steps_list, comp_flags = [], [], [], [], [], []
    success_flags = []
    for _ in range(episodes):
        start, dest = sample_pair(env, rng)
        out = run_sequential_episode(env, start, dest, select_action_fn, max_steps=max_steps)
        success_flags.append(1 if out['success'] else 0)
        steps_list.append(out['steps'])
        comp_flags.append(1 if out['computed'] else 0)
        if out['success']:
            totals.append(out['total'])
            props.append(out['prop'])
            txs.append(out['tx'])
            comps.append(out['comp'])
    return {
        'episodes': int(episodes),
        'success_rate': float(np.mean(success_flags)) if success_flags else 0.0,
        'avg_total': float(np.mean(totals)) if totals else float('nan'),
        'avg_prop': float(np.mean(props)) if props else float('nan'),
        'avg_tx': float(np.mean(txs)) if txs else float('nan'),
        'avg_comp': float(np.mean(comps)) if comps else float('nan'),
        'avg_steps': float(np.mean(steps_list)) if steps_list else float('nan'),
        'compute_rate': float(np.mean(comp_flags)) if comp_flags else 0.0,
        'num_success': int(np.sum(success_flags)),
        'num_total': int(len(success_flags)),
    }


def build_env(grid_size: int = DEFAULT_GRID_SIZE, cap: Optional[float] = None):
    env = FixedGridSatelliteNetwork(grid_size=grid_size)
    if cap is not None:
        set_uniform_capacity(env, cap)
    return env
