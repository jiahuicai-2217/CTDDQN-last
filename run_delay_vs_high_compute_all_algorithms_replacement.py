# -*- coding: utf-8 -*-
"""
run_delay_vs_high_compute_all_algorithms_final.py

重新绘制：不同算法在不同高算力卫星最大计算能力 Cmax 下的端到端时延曲线。

图的含义：
    x轴：高算力卫星最大计算能力 Cmax
    y轴：平均端到端时延 / s
    曲线：DDQN-route、GA-CT、PPO、QL-CT、DQN-CT、CTDDQN

与前面讨论保持一致：
    1. 两档算力：高算力卫星占 25%，低算力卫星占 75%。
    2. 星座轨道倾角默认补丁为 53°，轨道高度默认补丁为 550 km；
       如果你已经在 sunshi_last_multiseed_revision.py 中手动改过，也可以把 ENABLE_ORBIT_PATCH=False。
    3. 只画“时延图”，不画成功率图。
    4. 默认使用 penalized delay：满足 deadline 的任务计入真实端到端时延，
       未到达或超过 deadline 的任务计入 PENALTY_FACTOR * deadline。
       如果想复现传统 avg_total，可将 DELAY_METRIC 改为 "reached"。

运行：
    python run_delay_vs_high_compute_all_algorithms_final.py
"""

from __future__ import annotations

import copy
import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, List

import numpy as np
import pandas as pd

import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "SimHei", "Microsoft YaHei"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

try:
    from scipy import stats
except Exception:
    stats = None

import sunshi_last_multiseed_revision as smr
import fair_baseline_common as fbc

from fair_baseline_common import sample_pair, _valid_actions
from sunshi_last_multiseed_revision import set_global_seed, link_delays
from dynamic_env_utils_final import (
    DEFAULT_FINAL_CFG,
    patch_global_task_params,
    set_all_global_seed,
    build_dynamic_env,
    reset_episode_internal_flags,
)

from DDQN_RoutingOnly_final import train_ddqn_route_only_final, _route_only_valid_actions
from DQN_CT_dynamic_final import train_dqn_ct_final
from QL_CT_dynamic_final import train_ql_ct_final
from PPO_dynamic_final import train_ppo_final, heuristic_scores, heuristic_action
from CTDDQN_dynamic_final import train_eval_ctddqn_final, _select_ctddqn_action
from GA_CT_fair import GACTPlanner


# ============================================================
# 1. 实验参数
# ============================================================

GRID_SIZE = 15

# 横坐标。低算力固定为 50，因此不建议出现小于 50 的 Cmax。
HIGH_COMPUTE_LEVELS = (50, 100, 150, 200, 250, 300)

# 快速出图用单 seed；正式论文建议改成 (0, 1, 2, 3, 4)
SEEDS = (0,)

# 正式论文建议 3000 或 5000；快速调试可改成 300
TRAIN_EPISODES = 3000
EVAL_EPISODES = 100
MAX_STEPS = 120
PRINT_EVERY = 100

# 两档算力配置
LOW_COMPUTE = 50.0
HIGH_COMPUTE_RATIO = 0.25
COMPUTE_JITTER = 0.08

# 轨道参数补丁
ENABLE_ORBIT_PATCH = True
ORBIT_ALTITUDE_KM = 550.0
ORBIT_INCLINATION_DEG = 53.0

# 时延统计方式：
#   "penalized": 未到达或超过 deadline 的任务按 penalty_factor * deadline 计入，推荐论文使用；
#   "reached":   只统计到达任务真实时延，和旧 avg_total 逻辑一致。
DELAY_METRIC = "penalized"
PENALTY_FACTOR = 2.0

# GA 参数
GA_POP_SIZE = 12
GA_GENERATIONS = 10
GA_STALE_PLANNING = True
GA_PLANNING_LAG = 5
GA_PLANNING_OVERHEAD = 0.14

OUT_DIR = Path("delay_vs_high_compute_final_results")


# ============================================================
# 2. 可选：轨道参数补丁
# ============================================================

def apply_orbit_patch() -> None:
    """
    在不直接编辑 sunshi_last_multiseed_revision.py 的情况下，
    将 FixedGridSatelliteNetwork 初始化后的轨道高度和倾角重建为指定值。
    """
    if not ENABLE_ORBIT_PATCH:
        return

    cls = smr.FixedGridSatelliteNetwork
    if getattr(cls, "_orbit_patch_applied_final_plot", False):
        return

    original_init = cls.__init__

    def patched_init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.h_km = float(ORBIT_ALTITUDE_KM)
        self.incl_deg = float(ORBIT_INCLINATION_DEG)
        try:
            self.r_eci, self.r_ecef = self._all_sat_positions(self.t0)
            self.r_gs = self._all_ground_positions(self.t0)
            self.link_meta = {}
            self._rebuild_gs_links(elev_mask_deg=10.0)
            self.link_weights = self._init_link_weights()
            self._compute_mean_link_costs()
        except Exception as e:
            print(f"[Warning] Orbit patch failed: {e}")

    cls.__init__ = patched_init
    cls._orbit_patch_applied_final_plot = True

    if hasattr(fbc, "FixedGridSatelliteNetwork"):
        fbc.FixedGridSatelliteNetwork = cls

    print(f"[Orbit Patch] altitude={ORBIT_ALTITUDE_KM} km, inclination={ORBIT_INCLINATION_DEG} deg")


# ============================================================
# 3. 两档算力配置
# ============================================================

def set_two_tier_compute_config(cmax: float) -> None:
    """
    高/低两档算力：
        高算力卫星：cmax，占 25%
        低算力卫星：LOW_COMPUTE，占 75%

    兼容旧 dynamic_env_utils_final.py：
        如果 FinalDynamicConfig 里仍有 mid_compute，将 mid_compute 也设置成 LOW_COMPUTE。
    """
    DEFAULT_FINAL_CFG.grid_size = int(GRID_SIZE)
    DEFAULT_FINAL_CFG.low_compute = float(LOW_COMPUTE)
    DEFAULT_FINAL_CFG.high_compute = float(cmax)
    DEFAULT_FINAL_CFG.high_compute_ratio = float(HIGH_COMPUTE_RATIO)
    DEFAULT_FINAL_CFG.compute_jitter = float(COMPUTE_JITTER)

    if hasattr(DEFAULT_FINAL_CFG, "mid_compute"):
        DEFAULT_FINAL_CFG.mid_compute = float(LOW_COMPUTE)

    patch_global_task_params(DEFAULT_FINAL_CFG)


# ============================================================
# 4. 通用评估函数：只返回时延
# ============================================================

def evaluate_delay_for_agent(
    agent: Any,
    action_fn: Callable,
    algorithm: str,
    cmax: float,
    grid_size: int = GRID_SIZE,
    episodes: int = EVAL_EPISODES,
    eval_seed: int = 2026,
    max_steps: int = MAX_STEPS,
    delay_metric: str = DELAY_METRIC,
    penalty_factor: float = PENALTY_FACTOR,
) -> Dict[str, Any]:
    set_two_tier_compute_config(cmax)
    set_global_seed(eval_seed)
    set_all_global_seed(eval_seed)

    deadline = float(DEFAULT_FINAL_CFG.deadline_s)
    penalty_delay = float(penalty_factor * deadline)
    rng = random.Random(eval_seed)

    reached_delays = []
    penalized_delays = []
    success_flags = []
    reach_flags = []
    compute_flags = []
    hop_list = []

    for ep in range(int(episodes)):
        env = build_dynamic_env(grid_size=grid_size, seed=eval_seed, episode_idx=ep, cfg=DEFAULT_FINAL_CFG)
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
            prev2 = getattr(env, "_prev2_node", None)
            valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)
            action = int(action_fn(agent, env, state, valid, cur, dest, has_compute, data_factor))

            old_node = cur
            old_has = has_compute
            old_df = data_factor

            (next_state, reward, done, cur, visited,
             has_compute, compute_node, comp_lat_step, link_lat_step, data_factor) = env.step(
                cur, action, dest, visited, step,
                has_compute=has_compute, compute_node=compute_node, data_factor=data_factor,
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

        total_delay = float(prop_s + tx_s + comp_s)
        success = bool(reached and total_delay <= deadline)

        reach_flags.append(1 if reached else 0)
        success_flags.append(1 if success else 0)
        compute_flags.append(1 if computed else 0)

        if reached:
            reached_delays.append(total_delay)
            hop_list.append(step + 1)

        if success:
            penalized_delays.append(total_delay)
        else:
            penalized_delays.append(penalty_delay)

    avg_reached = float(np.mean(reached_delays)) if reached_delays else np.nan
    avg_penalized = float(np.mean(penalized_delays)) if penalized_delays else np.nan

    if delay_metric == "reached":
        delay_value = avg_reached
    elif delay_metric == "penalized":
        delay_value = avg_penalized
    else:
        raise ValueError("delay_metric must be 'penalized' or 'reached'")

    return {
        "algorithm": algorithm,
        "Cmax": float(cmax),
        "episodes": int(episodes),
        "eval_seed": int(eval_seed),
        "delay_metric": delay_metric,
        "delay_value": delay_value,
        "avg_reached_delay": avg_reached,
        "avg_penalized_delay": avg_penalized,
        "success_rate": float(np.mean(success_flags)) if success_flags else 0.0,
        "reach_rate": float(np.mean(reach_flags)) if reach_flags else 0.0,
        "compute_rate": float(np.mean(compute_flags)) if compute_flags else 0.0,
        "avg_hops": float(np.mean(hop_list)) if hop_list else np.nan,
        "deadline_s": deadline,
        "penalty_delay": penalty_delay,
    }


# ============================================================
# 5. 各算法 action_fn
# ============================================================

def action_ddqn_route(agent, env, state, valid, cur, dest, has_compute, data_factor):
    prev2 = getattr(env, "_prev2_node", None)
    valid_route = _route_only_valid_actions(env, cur, prev2=prev2)
    return agent.act(state, training=False, valid=valid_route)


def action_dqn_ct(agent, env, state, valid, cur, dest, has_compute, data_factor):
    return agent.act(state, training=False, valid=valid)


def action_ql_ct(agent, env, state, valid, cur, dest, has_compute, data_factor):
    s = agent.state_key(env, cur, dest, has_compute, data_factor)
    return agent.act(env, s, cur, dest, valid, has_compute, data_factor, training=False)


def action_ppo(agent, env, state, valid, cur, dest, has_compute, data_factor):
    scores = heuristic_scores(env, cur, dest, valid, has_compute, data_factor)
    action, _, _ = agent.act(state, valid, deterministic=True, prior_scores=scores, prior_weight=1.35)
    h = heuristic_action(env, cur, dest, valid, has_compute, data_factor)

    ci, cj = env._get_grid_position(cur)
    di, dj = env._get_grid_position(dest)
    before = abs(ci - di) + abs(cj - dj)

    if action in (0, 1, 2, 3):
        ni, nj = ci, cj
        if action == 0:
            ni -= 1
        elif action == 1:
            nj += 1
        elif action == 2:
            ni += 1
        elif action == 3:
            nj -= 1
        after = abs(ni - di) + abs(nj - dj)

        hi, hj = ci, cj
        if h == 0:
            hi -= 1
        elif h == 1:
            hj += 1
        elif h == 2:
            hi += 1
        elif h == 3:
            hj -= 1
        h_after = abs(hi - di) + abs(hj - dj)

        if (after >= before or after > h_after) and h in valid:
            return int(h)

    if action == 4:
        return int(action)
    if h in valid:
        return int(h)
    return int(action)


def action_ctddqn(agent, env, state, valid, cur, dest, has_compute, data_factor):
    return _select_ctddqn_action(
        agent, env, state, valid, cur, dest, has_compute, data_factor,
        step_count=0, training=False,
    )


# ============================================================
# 6. GA-CT 专用评估
# ============================================================

def _edge_delay_safe(env, u, v, df):
    if (u, v) not in getattr(env, "link_meta", {}):
        return float("inf"), float("inf"), float("inf")
    return link_delays(env, u, v, has_compute=False, data_factor=df)


def evaluate_delay_for_ga(
    cmax: float,
    grid_size: int = GRID_SIZE,
    episodes: int = EVAL_EPISODES,
    eval_seed: int = 2026,
    delay_metric: str = DELAY_METRIC,
    penalty_factor: float = PENALTY_FACTOR,
) -> Dict[str, Any]:
    set_two_tier_compute_config(cmax)
    set_global_seed(eval_seed)
    set_all_global_seed(eval_seed)

    deadline = float(DEFAULT_FINAL_CFG.deadline_s)
    penalty_delay = float(penalty_factor * deadline)
    rng = random.Random(eval_seed)

    reached_delays = []
    penalized_delays = []
    success_flags = []
    reach_flags = []
    compute_flags = []
    hop_list = []

    for ep in range(int(episodes)):
        exec_env = build_dynamic_env(grid_size=grid_size, seed=eval_seed, episode_idx=ep, cfg=DEFAULT_FINAL_CFG)
        planning_idx = max(0, ep - int(GA_PLANNING_LAG)) if GA_STALE_PLANNING else ep
        plan_env = build_dynamic_env(grid_size=grid_size, seed=eval_seed, episode_idx=planning_idx, cfg=DEFAULT_FINAL_CFG)
        reset_episode_internal_flags(exec_env)
        reset_episode_internal_flags(plan_env)

        start, dest = sample_pair(exec_env, rng)
        planner = GACTPlanner(pop_size=GA_POP_SIZE, generations=GA_GENERATIONS, seed=eval_seed + ep)
        plan = planner.solve(plan_env, start, dest)

        path = plan.get("path", [])
        compute_node = int(plan.get("compute_node", -1))
        ok = bool(path and path[0] == start and path[-1] == dest)

        df = 1.0
        computed = False
        prop_s = tx_s = comp_s = 0.0

        if ok:
            for u, v in zip(path[:-1], path[1:]):
                if (not computed) and compute_node != -1 and u == compute_node and u < exec_env.num_sats:
                    comp_s += float(exec_env.compute_time_here(u, data_factor=df))
                    df *= float(exec_env.compression_ratio)
                    computed = True

                pr, tx, total = _edge_delay_safe(exec_env, u, v, df)
                if not np.isfinite(total):
                    ok = False
                    break
                prop_s += float(pr)
                tx_s += float(tx)

        if ok:
            total_delay = float(prop_s + tx_s + comp_s + GA_PLANNING_OVERHEAD)
            success = bool(total_delay <= deadline)
            reach_flags.append(1)
            success_flags.append(1 if success else 0)
            compute_flags.append(1 if computed else 0)
            reached_delays.append(total_delay)
            hop_list.append(max(0, len(path) - 1))
            penalized_delays.append(total_delay if success else penalty_delay)
        else:
            reach_flags.append(0)
            success_flags.append(0)
            compute_flags.append(0)
            penalized_delays.append(penalty_delay)

    avg_reached = float(np.mean(reached_delays)) if reached_delays else np.nan
    avg_penalized = float(np.mean(penalized_delays)) if penalized_delays else np.nan
    delay_value = avg_reached if delay_metric == "reached" else avg_penalized

    return {
        "algorithm": "GA-CT",
        "Cmax": float(cmax),
        "episodes": int(episodes),
        "eval_seed": int(eval_seed),
        "delay_metric": delay_metric,
        "delay_value": delay_value,
        "avg_reached_delay": avg_reached,
        "avg_penalized_delay": avg_penalized,
        "success_rate": float(np.mean(success_flags)) if success_flags else 0.0,
        "reach_rate": float(np.mean(reach_flags)) if reach_flags else 0.0,
        "compute_rate": float(np.mean(compute_flags)) if compute_flags else 0.0,
        "avg_hops": float(np.mean(hop_list)) if hop_list else np.nan,
        "deadline_s": deadline,
        "penalty_delay": penalty_delay,
    }


# ============================================================
# 7. 运行一个 Cmax 和一个 seed
# ============================================================

def run_one_cmax_seed(cmax: float, seed: int) -> List[Dict[str, Any]]:
    set_two_tier_compute_config(cmax)
    set_global_seed(seed)
    set_all_global_seed(seed)

    rows = []
    eval_seed = 10000 + int(seed)

    print("\n" + "=" * 100)
    print(f"Running Cmax={cmax}, seed={seed}")
    print("=" * 100)

    print("\n[1/6] Training DDQN-route ...")
    ddqn_agent, _ = train_ddqn_route_only_final(
        grid_size=GRID_SIZE, episodes=TRAIN_EPISODES, max_steps=MAX_STEPS,
        seed=seed, print_every=PRINT_EVERY,
    )
    rows.append(evaluate_delay_for_agent(ddqn_agent, action_ddqn_route, "DDQN-route", cmax, eval_seed=eval_seed))

    print("\n[2/6] Evaluating GA-CT ...")
    rows.append(evaluate_delay_for_ga(cmax=cmax, eval_seed=eval_seed))

    print("\n[3/6] Training PPO ...")
    ppo_agent, _ = train_ppo_final(
        grid_size=GRID_SIZE, episodes=TRAIN_EPISODES, max_steps=MAX_STEPS,
        seed=seed, print_every=PRINT_EVERY,
    )
    rows.append(evaluate_delay_for_agent(ppo_agent, action_ppo, "PPO", cmax, eval_seed=eval_seed))

    print("\n[4/6] Training QL-CT ...")
    ql_agent, _ = train_ql_ct_final(
        grid_size=GRID_SIZE, episodes=TRAIN_EPISODES, max_steps=MAX_STEPS,
        seed=seed, print_every=PRINT_EVERY,
    )
    rows.append(evaluate_delay_for_agent(ql_agent, action_ql_ct, "QL-CT", cmax, eval_seed=eval_seed))

    print("\n[5/6] Training DQN-CT ...")
    dqn_agent, _ = train_dqn_ct_final(
        grid_size=GRID_SIZE, episodes=TRAIN_EPISODES, max_steps=MAX_STEPS,
        seed=seed, print_every=PRINT_EVERY,
    )
    rows.append(evaluate_delay_for_agent(dqn_agent, action_dqn_ct, "DQN-CT", cmax, eval_seed=eval_seed))

    print("\n[6/6] Training CTDDQN ...")
    _, ct_agent, _ = train_eval_ctddqn_final(
        grid_size=GRID_SIZE, episodes=TRAIN_EPISODES, eval_episodes=EVAL_EPISODES,
        seed=seed, out_dir=str(OUT_DIR / f"Cmax_{int(cmax)}_seed_{seed}" / "CTDDQN"),
        max_steps=MAX_STEPS, print_every=PRINT_EVERY,
    )
    rows.append(evaluate_delay_for_agent(ct_agent, action_ctddqn, "CTDDQN", cmax, eval_seed=eval_seed))

    point_dir = OUT_DIR / f"Cmax_{int(cmax)}_seed_{seed}"
    point_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(point_dir / "metrics.csv", index=False, encoding="utf-8-sig")
    return rows


# ============================================================
# 8. 汇总与绘图
# ============================================================

def mean_std_ci(values, confidence: float = 0.95) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": np.nan, "std": np.nan, "ci_half": np.nan}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1:
        t_value = float(stats.t.ppf((1 + confidence) / 2.0, df=n - 1)) if stats is not None else 1.96
        ci_half = float(t_value * std / math.sqrt(n))
    else:
        ci_half = 0.0
    return {"n": n, "mean": mean, "std": std, "ci_half": ci_half}


def summarize_results(raw_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (alg, cmax), g in raw_df.groupby(["algorithm", "Cmax"]):
        st = mean_std_ci(g["delay_value"].values)
        rows.append({
            "algorithm": alg,
            "Cmax": float(cmax),
            "n_seeds": int(st["n"]),
            "delay_mean": st["mean"],
            "delay_std": st["std"],
            "delay_ci": st["ci_half"],
            "success_rate_mean": float(np.mean(g["success_rate"].values)),
            "reach_rate_mean": float(np.mean(g["reach_rate"].values)),
            "compute_rate_mean": float(np.mean(g["compute_rate"].values)),
            "avg_reached_delay_mean": float(np.nanmean(g["avg_reached_delay"].values)),
            "avg_penalized_delay_mean": float(np.nanmean(g["avg_penalized_delay"].values)),
        })
    return pd.DataFrame(rows).sort_values(["algorithm", "Cmax"]).reset_index(drop=True)


def plot_delay_curve(summary_df: pd.DataFrame, out_png: Path) -> None:
    alg_order = ["DDQN-route", "GA-CT", "PPO", "QL-CT", "DQN-CT", "CTDDQN"]
    markers = {
        "DDQN-route": "^",
        "GA-CT": "x",
        "PPO": "*",
        "QL-CT": "s",
        "DQN-CT": "D",
        "CTDDQN": "o",
    }
    linestyles = {
        "DDQN-route": "-",
        "GA-CT": "--",
        "PPO": "-.",
        "QL-CT": "-",
        "DQN-CT": "-",
        "CTDDQN": "-",
    }

    plt.figure(figsize=(8.0, 6.0), dpi=500)
    for alg in alg_order:
        g = summary_df[summary_df["algorithm"] == alg].sort_values("Cmax")
        if g.empty:
            continue
        x = g["Cmax"].to_numpy(dtype=float)
        y = g["delay_mean"].to_numpy(dtype=float)
        yerr = g["delay_ci"].to_numpy(dtype=float)
        if np.nanmax(yerr) > 0:
            plt.errorbar(
                x, y, yerr=yerr, marker=markers.get(alg, "o"), linestyle=linestyles.get(alg, "-"),
                linewidth=1.5, markersize=4.2, capsize=3, label=alg,
            )
        else:
            plt.plot(
                x, y, marker=markers.get(alg, "o"), linestyle=linestyles.get(alg, "-"),
                linewidth=1.5, markersize=4.2, label=alg,
            )

    plt.xlabel(r"Maximum computing capacity of high-capacity satellites $C_{\max}$")
    plt.ylabel("Average end-to-end delay (s)")
    plt.grid(True, alpha=0.25, linestyle="--")
    plt.legend(fontsize=8.5, frameon=True)
    plt.tight_layout()
    plt.savefig(out_png, dpi=500)
    plt.close()
    print(f"Figure saved to: {out_png}")


# ============================================================
# 9. 主函数
# ============================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    apply_orbit_patch()

    config = {
        "grid_size": GRID_SIZE,
        "high_compute_levels": list(HIGH_COMPUTE_LEVELS),
        "seeds": list(SEEDS),
        "train_episodes": TRAIN_EPISODES,
        "eval_episodes": EVAL_EPISODES,
        "max_steps": MAX_STEPS,
        "low_compute": LOW_COMPUTE,
        "high_compute_ratio": HIGH_COMPUTE_RATIO,
        "compute_jitter": COMPUTE_JITTER,
        "delay_metric": DELAY_METRIC,
        "penalty_factor": PENALTY_FACTOR,
        "enable_orbit_patch": ENABLE_ORBIT_PATCH,
        "orbit_altitude_km": ORBIT_ALTITUDE_KM,
        "orbit_inclination_deg": ORBIT_INCLINATION_DEG,
        "ga_pop_size": GA_POP_SIZE,
        "ga_generations": GA_GENERATIONS,
        "ga_stale_planning": GA_STALE_PLANNING,
        "ga_planning_lag": GA_PLANNING_LAG,
        "ga_planning_overhead": GA_PLANNING_OVERHEAD,
        "default_final_cfg": copy.deepcopy(DEFAULT_FINAL_CFG).__dict__,
    }
    (OUT_DIR / "experiment_config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")

    all_rows: List[Dict[str, Any]] = []
    for cmax in HIGH_COMPUTE_LEVELS:
        for seed in SEEDS:
            rows = run_one_cmax_seed(cmax, seed)
            all_rows.extend(rows)
            pd.DataFrame(all_rows).to_csv(OUT_DIR / "raw_metrics_partial.csv", index=False, encoding="utf-8-sig")

    raw_df = pd.DataFrame(all_rows)
    raw_csv = OUT_DIR / "raw_metrics.csv"
    raw_df.to_csv(raw_csv, index=False, encoding="utf-8-sig")

    summary_df = summarize_results(raw_df)
    summary_csv = OUT_DIR / "summary_metrics.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    try:
        with pd.ExcelWriter(OUT_DIR / "delay_vs_high_compute_results.xlsx") as writer:
            raw_df.to_excel(writer, sheet_name="raw", index=False)
            summary_df.to_excel(writer, sheet_name="summary", index=False)
    except Exception as e:
        print(f"Excel save failed, CSV files are already saved. Reason: {e}")

    plot_delay_curve(summary_df, OUT_DIR / "delay_vs_high_compute.png")

    print("\n" + "=" * 100)
    print("Finished.")
    print(f"Raw metrics:     {raw_csv}")
    print(f"Summary metrics: {summary_csv}")
    print(f"Figure:          {OUT_DIR / 'delay_vs_high_compute.png'}")
    print("=" * 100)


if __name__ == "__main__":
    main()
