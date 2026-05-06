# -*- coding: utf-8 -*-
"""
run_fig5_reward_delay_training_curves.py

用途：
    针对审稿意见“累计奖励不能直接等价于端到端时延”，重新生成图5：
    (a) 训练过程累计奖励曲线；
    (b) 训练过程中验证端到端时延曲线。

核心思路：
    1. 累计奖励只作为训练代理信号；
    2. 每隔 eval_interval 个训练回合，对当前策略进行一次独立验证；
    3. 验证时记录真实端到端时延：
       delay = propagation delay + transmission delay + computation delay；
    4. 为避免失败任务被剔除导致时延虚低，引入 penalized delay：
       - 成功任务：计入真实端到端时延；
       - 未到达或超过 deadline 的任务：计入 penalty_factor * deadline。
    5. 最终图中同时给出 reward 与 delay 曲线，从而形成“训练代理指标—最终QoS指标”的论证闭环。

运行：
    python run_fig5_reward_delay_training_curves.py

输出：
    fig5_reward_delay_training_results/
        fig5a_training_reward.png
        fig5b_validation_delay.png
        fig5_reward_delay_2panel.png
        fig5_training_reward_raw.csv
        fig5_validation_delay_raw.csv
        fig5_final_summary.csv

依赖：
    dynamic_env_utils_final.py
    fair_baseline_common.py
    sunshi_last_multiseed_revision.py
    QL_CT_dynamic_final.py
    DQN_CT_dynamic_final.py
    CTDDQN_dynamic_final.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt

try:
    from scipy import stats
except Exception:
    stats = None

from sunshi_last_multiseed_revision import set_global_seed, link_delays
from fair_baseline_common import sample_pair, _valid_actions
from dynamic_env_utils_final import (
    DEFAULT_FINAL_CFG,
    patch_global_task_params,
    set_all_global_seed,
    build_dynamic_env,
    reset_episode_internal_flags,
)

from QL_CT_dynamic_final import (
    QLCTFinalAgent,
    _shape_reward as ql_shape_reward,
)

from DQN_CT_dynamic_final import (
    DQNCTFinalAgent,
    _shape_reward as dqn_shape_reward,
)

from CTDDQN_dynamic_final import (
    CTDDQNFinalAgent,
    _select_ctddqn_action,
    _shape_reward as ctddqn_shape_reward,
)


# ============================================================
# 1. 实验配置
# ============================================================

GRID_SIZE = 15
TRAIN_EPISODES = 3000
MAX_STEPS = 120

# 审稿回复建议至少5个随机种子；算力紧张时可先设为 (0,)
SEEDS = (0, 1, 2, 3, 4)

# 每隔多少训练回合验证一次端到端时延
EVAL_INTERVAL = 100
EVAL_EPISODES = 100

# 失败或超时任务的时延惩罚系数
PENALTY_FACTOR = 2.0

# 曲线平滑窗口。奖励是逐episode记录，波动较大，建议平滑；
# 验证时延每100回合一个点，一般不需要强平滑。
REWARD_SMOOTH_WINDOW = 50

OUT_DIR = Path("fig5_reward_delay_training_results")


# 如果你已在 dynamic_env_utils_final.py 中统一设置两档算力，可保持 False。
# 如果当前实验需要强制两档算力，可改 True。
USE_TWO_TIER_COMPUTE = False
LOW_COMPUTE = 50.0
HIGH_COMPUTE = 100.0
HIGH_COMPUTE_RATIO = 0.25


# ============================================================
# 2. 通用工具函数
# ============================================================

def configure_experiment(seed: int = 0) -> None:
    """
    统一实验配置和随机种子。
    """
    if USE_TWO_TIER_COMPUTE:
        DEFAULT_FINAL_CFG.low_compute = float(LOW_COMPUTE)
        DEFAULT_FINAL_CFG.high_compute = float(HIGH_COMPUTE)
        DEFAULT_FINAL_CFG.high_compute_ratio = float(HIGH_COMPUTE_RATIO)
        if hasattr(DEFAULT_FINAL_CFG, "mid_compute"):
            DEFAULT_FINAL_CFG.mid_compute = float(LOW_COMPUTE)

    patch_global_task_params(DEFAULT_FINAL_CFG)
    set_global_seed(seed)
    set_all_global_seed(seed)


def moving_average(values: List[float], window: int) -> np.ndarray:
    """
    NaN-safe moving average.
    """
    arr = np.asarray(values, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    window = max(1, int(window))

    last = np.nan
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        seg = arr[lo : i + 1]
        seg = seg[np.isfinite(seg)]
        if len(seg) > 0:
            last = float(np.mean(seg))
            out[i] = last
        else:
            out[i] = last
    return out


def mean_ci(curves: List[np.ndarray], confidence: float = 0.95) -> Tuple[np.ndarray, np.ndarray]:
    """
    对多seed曲线计算均值和95%CI半宽。
    """
    if not curves:
        return np.array([]), np.array([])

    min_len = min(len(c) for c in curves)
    data = np.vstack([np.asarray(c[:min_len], dtype=np.float64) for c in curves])

    mean = np.nanmean(data, axis=0)

    if data.shape[0] > 1:
        std = np.nanstd(data, axis=0, ddof=1)
        if stats is not None:
            t_value = float(stats.t.ppf(0.975, df=data.shape[0] - 1))
        else:
            t_value = 1.96
        half = t_value * std / math.sqrt(data.shape[0])
    else:
        half = np.zeros_like(mean)

    return mean, half


def calc_delay_convergence_episode(eval_axis: List[int], delay_curve: List[float],
                                   tolerance: float = 0.05, patience: int = 3) -> int:
    """
    用验证端到端时延定义收敛轮次：
    若从某个评估点开始，连续 patience 个点均进入最终稳定时延的 (1+tolerance) 范围内，
    则认为该点对应的训练回合为时延收敛回合。
    """
    x = np.asarray(eval_axis, dtype=np.int64)
    y = np.asarray(delay_curve, dtype=np.float64)

    valid = np.isfinite(y)
    if valid.sum() < max(3, patience):
        return int(x[-1]) if len(x) > 0 else TRAIN_EPISODES

    final_vals = y[valid]
    final_k = min(5, len(final_vals))
    final_ref = float(np.mean(final_vals[-final_k:]))
    threshold = final_ref * (1.0 + tolerance)

    for i in range(0, len(y) - patience + 1):
        seg = y[i : i + patience]
        if np.all(np.isfinite(seg)) and np.all(seg <= threshold):
            return int(x[i])

    return int(x[-1])


# ============================================================
# 3. 端到端时延验证函数
# ============================================================

def evaluate_delay_curve_point(
    agent: Any,
    action_fn: Callable,
    grid_size: int,
    episodes: int,
    eval_seed: int,
    max_steps: int,
    name: str,
) -> Dict[str, float]:
    """
    对当前训练策略做一次独立验证，记录真实端到端时延。

    返回：
        avg_success_delay:
            只统计满足 deadline 的成功任务真实时延；
        avg_reached_delay:
            只统计到达目的节点任务真实时延；
        avg_penalized_delay:
            成功任务真实时延，未到达/超时任务计入 2*deadline；
        success_rate:
            到达且满足 deadline 的任务比例；
        reach_rate:
            到达目的节点的任务比例。
    """
    deadline = float(DEFAULT_FINAL_CFG.deadline_s)
    penalty_delay = float(PENALTY_FACTOR * deadline)

    rng = random.Random(eval_seed)

    success_delays = []
    reached_delays = []
    penalized_delays = []
    success_flags = []
    reach_flags = []

    for ep in range(int(episodes)):
        env = build_dynamic_env(
            grid_size=grid_size,
            seed=eval_seed,
            episode_idx=ep,
            cfg=DEFAULT_FINAL_CFG,
        )
        reset_episode_internal_flags(env)

        start, dest = sample_pair(env, rng)

        cur = start
        visited = {start}
        has_compute = False
        compute_node = None
        data_factor = 1.0
        state = env.get_state(cur, dest, visited, 0, has_compute=has_compute, data_factor=data_factor)

        prop_s = 0.0
        tx_s = 0.0
        comp_s = 0.0
        reached = False

        for step in range(int(max_steps)):
            prev2 = getattr(env, "_prev2_node", None)
            valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)

            action = int(action_fn(agent, env, state, valid, cur, dest, has_compute, data_factor))

            old_node = cur
            old_has = has_compute
            old_df = data_factor

            (
                next_state,
                reward,
                done,
                cur,
                visited,
                has_compute,
                compute_node,
                comp_lat_step,
                link_lat_step,
                data_factor,
            ) = env.step(
                cur,
                action,
                dest,
                visited,
                step,
                has_compute=has_compute,
                compute_node=compute_node,
                data_factor=data_factor,
            )

            if (old_node, cur) in env.link_meta and cur != old_node:
                pr, tx, _ = link_delays(env, old_node, cur, old_has, old_df)
                prop_s += float(pr)
                tx_s += float(tx)

            if comp_lat_step > 0 and has_compute:
                comp_s += float(comp_lat_step)

            state = next_state

            if done:
                reached = (cur == dest)
                break

        total_delay = float(prop_s + tx_s + comp_s)
        success = bool(reached and total_delay <= deadline)

        success_flags.append(1 if success else 0)
        reach_flags.append(1 if reached else 0)

        if reached:
            reached_delays.append(total_delay)

        if success:
            success_delays.append(total_delay)
            penalized_delays.append(total_delay)
        else:
            penalized_delays.append(penalty_delay)

    return {
        "algorithm": name,
        "avg_success_delay": float(np.mean(success_delays)) if success_delays else np.nan,
        "avg_reached_delay": float(np.mean(reached_delays)) if reached_delays else np.nan,
        "avg_penalized_delay": float(np.mean(penalized_delays)) if penalized_delays else np.nan,
        "success_rate": float(np.mean(success_flags)) if success_flags else 0.0,
        "reach_rate": float(np.mean(reach_flags)) if reach_flags else 0.0,
    }


# ============================================================
# 4. 各算法动作函数
# ============================================================

def ql_action_fn(agent, env, state, valid, cur, dest, has_compute, data_factor):
    s = agent.state_key(env, cur, dest, has_compute, data_factor)
    return agent.act(env, s, cur, dest, valid, has_compute, data_factor, training=False)


def dqn_action_fn(agent, env, state, valid, cur, dest, has_compute, data_factor):
    return agent.act(state, training=False, valid=valid)


def ctddqn_action_fn(agent, env, state, valid, cur, dest, has_compute, data_factor):
    return _select_ctddqn_action(
        agent,
        env,
        state,
        valid,
        cur,
        dest,
        has_compute,
        data_factor,
        step_count=0,
        training=False,
    )


# ============================================================
# 5. QL-CT 训练 + 周期验证
# ============================================================

def train_ql_with_delay(seed: int) -> Dict[str, Any]:
    configure_experiment(seed)
    agent = QLCTFinalAgent(seed=seed, eps_decay_steps=max(2000, int(TRAIN_EPISODES * 0.75)))
    rng = random.Random(seed)

    returns = []
    eval_axis = []
    val_penalized_delay = []
    val_success_delay = []
    val_success_rate = []

    for ep in range(int(TRAIN_EPISODES)):
        env = build_dynamic_env(
            grid_size=GRID_SIZE,
            seed=seed,
            episode_idx=ep // max(1, DEFAULT_FINAL_CFG.dynamic_update_interval),
            cfg=DEFAULT_FINAL_CFG,
        )
        reset_episode_internal_flags(env)

        start, dest = sample_pair(env, rng)
        cur = start
        visited = {start}
        has_compute = False
        compute_node = None
        data_factor = 1.0
        total_reward = 0.0

        for step in range(int(MAX_STEPS)):
            prev2 = getattr(env, "_prev2_node", None)
            valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)

            s = agent.state_key(env, cur, dest, has_compute, data_factor)
            action = agent.act(env, s, cur, dest, valid, has_compute, data_factor, training=True)

            old_node = cur
            old_visited = set(visited)

            (
                next_state,
                reward,
                done,
                next_node,
                visited,
                has_compute2,
                compute_node2,
                comp_lat_step,
                link_lat_step,
                data_factor2,
            ) = env.step(
                cur,
                action,
                dest,
                visited,
                step,
                has_compute=has_compute,
                compute_node=compute_node,
                data_factor=data_factor,
            )

            shaped = ql_shape_reward(env, old_node, next_node, dest, old_visited, float(reward), step)

            prev2_next = getattr(env, "_prev2_node", None)
            valid_next = _valid_actions(env, next_node, has_compute2, data_factor2, prev2=prev2_next)
            s2 = agent.state_key(env, next_node, dest, has_compute2, data_factor2)

            agent.update(s, action, shaped, s2, done, valid_next)

            cur = next_node
            has_compute = has_compute2
            compute_node = compute_node2
            data_factor = data_factor2
            total_reward += shaped

            if done:
                break

        returns.append(float(total_reward))

        if (ep + 1) % EVAL_INTERVAL == 0 or (ep + 1) == TRAIN_EPISODES:
            metrics = evaluate_delay_curve_point(
                agent,
                ql_action_fn,
                GRID_SIZE,
                EVAL_EPISODES,
                eval_seed=100000 + 1000 * seed + ep + 1,
                max_steps=MAX_STEPS,
                name="QL-CT",
            )
            eval_axis.append(ep + 1)
            val_penalized_delay.append(metrics["avg_penalized_delay"])
            val_success_delay.append(metrics["avg_success_delay"])
            val_success_rate.append(metrics["success_rate"])
            print(
                f"[QL-CT][seed={seed}] ep={ep+1}/{TRAIN_EPISODES} "
                f"reward_ma={np.mean(returns[-50:]):.3f} "
                f"delay={metrics['avg_penalized_delay']:.4f} "
                f"success={metrics['success_rate']:.3f}"
            )

    return {
        "algorithm": "QL-CT",
        "seed": seed,
        "returns": returns,
        "eval_axis": eval_axis,
        "val_penalized_delay": val_penalized_delay,
        "val_success_delay": val_success_delay,
        "val_success_rate": val_success_rate,
        "delay_convergence_episode": calc_delay_convergence_episode(eval_axis, val_penalized_delay),
    }


# ============================================================
# 6. DQN-CT 训练 + 周期验证
# ============================================================

def train_dqn_with_delay(seed: int) -> Dict[str, Any]:
    configure_experiment(seed)
    agent = DQNCTFinalAgent()
    rng = random.Random(seed)

    returns = []
    losses = []
    eval_axis = []
    val_penalized_delay = []
    val_success_delay = []
    val_success_rate = []

    for ep in range(int(TRAIN_EPISODES)):
        env = build_dynamic_env(
            grid_size=GRID_SIZE,
            seed=seed,
            episode_idx=ep // max(1, DEFAULT_FINAL_CFG.dynamic_update_interval),
            cfg=DEFAULT_FINAL_CFG,
        )
        reset_episode_internal_flags(env)

        start, dest = sample_pair(env, rng)
        cur = start
        visited = {start}
        has_compute = False
        compute_node = None
        data_factor = 1.0
        state = env.get_state(cur, dest, visited, 0, has_compute=has_compute, data_factor=data_factor)

        total_reward = 0.0
        total_loss = 0.0
        n_updates = 0

        for step in range(int(MAX_STEPS)):
            prev2 = getattr(env, "_prev2_node", None)
            valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)

            action = agent.act(state, training=True, valid=valid)

            old_node = cur
            old_df = data_factor
            old_visited = set(visited)

            (
                next_state,
                reward,
                done,
                cur,
                visited,
                has_compute,
                compute_node,
                comp_lat_step,
                link_lat_step,
                data_factor,
            ) = env.step(
                cur,
                action,
                dest,
                visited,
                step,
                has_compute=has_compute,
                compute_node=compute_node,
                data_factor=data_factor,
            )

            shaped = dqn_shape_reward(
                env,
                old_node,
                cur,
                dest,
                old_visited,
                float(reward),
                comp_lat_step,
                link_lat_step,
                old_df,
                data_factor,
            )

            prev2_next = getattr(env, "_prev2_node", None)
            valid_next = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2_next)

            agent.remember(state, action, shaped, next_state, done, valid_next)
            state = next_state
            total_reward += shaped

            if len(agent.memory) >= agent.batch_size:
                total_loss += agent.replay()
                n_updates += 1

            if done:
                break

        returns.append(float(total_reward))
        losses.append(float(total_loss / n_updates) if n_updates else np.nan)

        if (ep + 1) % EVAL_INTERVAL == 0 or (ep + 1) == TRAIN_EPISODES:
            metrics = evaluate_delay_curve_point(
                agent,
                dqn_action_fn,
                GRID_SIZE,
                EVAL_EPISODES,
                eval_seed=200000 + 1000 * seed + ep + 1,
                max_steps=MAX_STEPS,
                name="DQN-CT",
            )
            eval_axis.append(ep + 1)
            val_penalized_delay.append(metrics["avg_penalized_delay"])
            val_success_delay.append(metrics["avg_success_delay"])
            val_success_rate.append(metrics["success_rate"])
            print(
                f"[DQN-CT][seed={seed}] ep={ep+1}/{TRAIN_EPISODES} "
                f"reward_ma={np.mean(returns[-50:]):.3f} "
                f"delay={metrics['avg_penalized_delay']:.4f} "
                f"success={metrics['success_rate']:.3f}"
            )

    return {
        "algorithm": "DQN-CT",
        "seed": seed,
        "returns": returns,
        "losses": losses,
        "eval_axis": eval_axis,
        "val_penalized_delay": val_penalized_delay,
        "val_success_delay": val_success_delay,
        "val_success_rate": val_success_rate,
        "delay_convergence_episode": calc_delay_convergence_episode(eval_axis, val_penalized_delay),
    }


# ============================================================
# 7. CTDDQN 训练 + 周期验证
# ============================================================

def train_ctddqn_with_delay(seed: int) -> Dict[str, Any]:
    configure_experiment(seed)
    agent = CTDDQNFinalAgent()
    rng = random.Random(seed)

    returns = []
    losses = []
    eval_axis = []
    val_penalized_delay = []
    val_success_delay = []
    val_success_rate = []

    for ep in range(int(TRAIN_EPISODES)):
        env = build_dynamic_env(
            grid_size=GRID_SIZE,
            seed=seed,
            episode_idx=ep // max(1, DEFAULT_FINAL_CFG.dynamic_update_interval),
            cfg=DEFAULT_FINAL_CFG,
        )
        reset_episode_internal_flags(env)

        start, dest = sample_pair(env, rng)
        cur = start
        visited = {start}
        has_compute = False
        compute_node = None
        data_factor = 1.0
        state = env.get_state(cur, dest, visited, 0, has_compute=has_compute, data_factor=data_factor)

        total_reward = 0.0
        total_loss = 0.0
        n_updates = 0

        for step in range(int(MAX_STEPS)):
            prev2 = getattr(env, "_prev2_node", None)
            valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)

            action = _select_ctddqn_action(
                agent,
                env,
                state,
                valid,
                cur,
                dest,
                has_compute,
                data_factor,
                step_count=step,
                training=True,
                episode=ep,
                total_episodes=TRAIN_EPISODES,
            )

            old_node = cur
            old_df = data_factor
            old_visited = set(visited)

            (
                next_state,
                reward,
                done,
                cur,
                visited,
                has_compute,
                compute_node,
                comp_lat_step,
                link_lat_step,
                data_factor,
            ) = env.step(
                cur,
                int(action),
                dest,
                visited,
                step,
                has_compute=has_compute,
                compute_node=compute_node,
                data_factor=data_factor,
            )

            shaped = ctddqn_shape_reward(
                env,
                old_node,
                cur,
                dest,
                old_visited,
                float(reward),
                comp_lat_step,
                link_lat_step,
                old_df,
                data_factor,
                has_compute,
                step,
            )

            prev2_next = getattr(env, "_prev2_node", None)
            valid_next = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2_next)

            comp_flag = bool(comp_lat_step > 0 or data_factor < old_df or int(action) == 4)
            agent.remember(state, action, shaped, next_state, done, valid_next, comp_flag=comp_flag)

            state = next_state
            total_reward += shaped

            if len(agent.memory) >= agent.batch_size:
                total_loss += agent.replay()
                n_updates += 1

            if done:
                break

        returns.append(float(total_reward))
        losses.append(float(total_loss / n_updates) if n_updates else np.nan)

        if (ep + 1) % EVAL_INTERVAL == 0 or (ep + 1) == TRAIN_EPISODES:
            metrics = evaluate_delay_curve_point(
                agent,
                ctddqn_action_fn,
                GRID_SIZE,
                EVAL_EPISODES,
                eval_seed=300000 + 1000 * seed + ep + 1,
                max_steps=MAX_STEPS,
                name="CTDDQN",
            )
            eval_axis.append(ep + 1)
            val_penalized_delay.append(metrics["avg_penalized_delay"])
            val_success_delay.append(metrics["avg_success_delay"])
            val_success_rate.append(metrics["success_rate"])
            print(
                f"[CTDDQN][seed={seed}] ep={ep+1}/{TRAIN_EPISODES} "
                f"reward_ma={np.mean(returns[-50:]):.3f} "
                f"delay={metrics['avg_penalized_delay']:.4f} "
                f"success={metrics['success_rate']:.3f}"
            )

    return {
        "algorithm": "CTDDQN",
        "seed": seed,
        "returns": returns,
        "losses": losses,
        "eval_axis": eval_axis,
        "val_penalized_delay": val_penalized_delay,
        "val_success_delay": val_success_delay,
        "val_success_rate": val_success_rate,
        "delay_convergence_episode": calc_delay_convergence_episode(eval_axis, val_penalized_delay),
    }


# ============================================================
# 8. 绘图与保存
# ============================================================

def plot_reward_curves(results: List[Dict[str, Any]], out_png: Path):
    algorithms = ["QL-CT", "DQN-CT", "CTDDQN"]
    markers = {"QL-CT": None, "DQN-CT": None, "CTDDQN": None}

    plt.figure(figsize=(8.0, 6.0), dpi=500)

    for alg in algorithms:
        curves = []
        for r in results:
            if r["algorithm"] == alg:
                smoothed = moving_average(r["returns"], REWARD_SMOOTH_WINDOW)
                curves.append(smoothed)

        if not curves:
            continue

        mean, half = mean_ci(curves)
        x = np.arange(1, len(mean) + 1)

        plt.plot(x, mean, linewidth=1.7, label=alg, marker=markers.get(alg))
        plt.fill_between(x, mean - half, mean + half, alpha=0.15)

    plt.xlabel("训练回合")
    plt.ylabel("累计奖励")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=500)
    plt.close()


def plot_delay_curves(results: List[Dict[str, Any]], out_png: Path):
    algorithms = ["QL-CT", "DQN-CT", "CTDDQN"]

    plt.figure(figsize=(8.0, 6.0), dpi=500)

    for alg in algorithms:
        curves = []
        axis = None
        for r in results:
            if r["algorithm"] == alg:
                curves.append(np.asarray(r["val_penalized_delay"], dtype=np.float64))
                axis = r["eval_axis"]

        if not curves or axis is None:
            continue

        mean, half = mean_ci(curves)
        x = np.asarray(axis[: len(mean)], dtype=np.float64)

        plt.plot(x, mean, linewidth=1.8, marker="o", markersize=3.5, label=alg)
        plt.fill_between(x, mean - half, mean + half, alpha=0.15)

    plt.xlabel("训练回合")
    plt.ylabel("验证端到端时延 / s")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=500)
    plt.close()


def plot_two_panel(results: List[Dict[str, Any]], out_png: Path):
    algorithms = ["QL-CT", "DQN-CT", "CTDDQN"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), dpi=300)

    # (a) Reward
    ax = axes[0]
    for alg in algorithms:
        curves = []
        for r in results:
            if r["algorithm"] == alg:
                curves.append(moving_average(r["returns"], REWARD_SMOOTH_WINDOW))
        if not curves:
            continue
        mean, half = mean_ci(curves)
        x = np.arange(1, len(mean) + 1)
        ax.plot(x, mean, linewidth=1.6, label=alg)
        ax.fill_between(x, mean - half, mean + half, alpha=0.15)
    ax.set_xlabel("训练回合")
    ax.set_ylabel("累计奖励")
    ax.grid(True, alpha=0.25)
    ax.set_title("(a) 累计奖励变化趋势")
    ax.legend(fontsize=8)

    # (b) Delay
    ax = axes[1]
    for alg in algorithms:
        curves = []
        axis = None
        for r in results:
            if r["algorithm"] == alg:
                curves.append(np.asarray(r["val_penalized_delay"], dtype=np.float64))
                axis = r["eval_axis"]
        if not curves or axis is None:
            continue
        mean, half = mean_ci(curves)
        x = np.asarray(axis[: len(mean)], dtype=np.float64)
        ax.plot(x, mean, linewidth=1.6, marker="o", markersize=3.0, label=alg)
        ax.fill_between(x, mean - half, mean + half, alpha=0.15)
    ax.set_xlabel("训练回合")
    ax.set_ylabel("验证端到端时延 / s")
    ax.grid(True, alpha=0.25)
    ax.set_title("(b) 端到端时延变化趋势")
    ax.legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(out_png, dpi=500)
    plt.close()


def save_csv(results: List[Dict[str, Any]], out_dir: Path):
    reward_rows = []
    delay_rows = []
    summary_rows = []

    for r in results:
        alg = r["algorithm"]
        seed = r["seed"]

        for ep, val in enumerate(r["returns"], start=1):
            reward_rows.append({
                "algorithm": alg,
                "seed": seed,
                "episode": ep,
                "return": float(val),
            })

        for ep, d1, d2, sr in zip(
            r["eval_axis"],
            r["val_penalized_delay"],
            r["val_success_delay"],
            r["val_success_rate"],
        ):
            delay_rows.append({
                "algorithm": alg,
                "seed": seed,
                "episode": int(ep),
                "penalized_delay": float(d1),
                "success_delay": float(d2) if np.isfinite(d2) else np.nan,
                "success_rate": float(sr),
            })

        summary_rows.append({
            "algorithm": alg,
            "seed": seed,
            "final_return_mean_last100": float(np.mean(r["returns"][-100:])),
            "final_penalized_delay": float(r["val_penalized_delay"][-1]),
            "final_success_delay": float(r["val_success_delay"][-1]) if np.isfinite(r["val_success_delay"][-1]) else np.nan,
            "final_success_rate": float(r["val_success_rate"][-1]),
            "delay_convergence_episode": int(r["delay_convergence_episode"]),
        })

    pd.DataFrame(reward_rows).to_csv(out_dir / "fig5_training_reward_raw.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(delay_rows).to_csv(out_dir / "fig5_validation_delay_raw.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary_rows).to_csv(out_dir / "fig5_final_summary.csv", index=False, encoding="utf-8-sig")


# ============================================================
# 9. 主函数
# ============================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    config = {
        "grid_size": GRID_SIZE,
        "train_episodes": TRAIN_EPISODES,
        "max_steps": MAX_STEPS,
        "seeds": list(SEEDS),
        "eval_interval": EVAL_INTERVAL,
        "eval_episodes": EVAL_EPISODES,
        "penalty_factor": PENALTY_FACTOR,
        "deadline_s": float(DEFAULT_FINAL_CFG.deadline_s),
        "reward_smooth_window": REWARD_SMOOTH_WINDOW,
        "use_two_tier_compute": USE_TWO_TIER_COMPUTE,
        "low_compute": LOW_COMPUTE,
        "high_compute": HIGH_COMPUTE,
        "high_compute_ratio": HIGH_COMPUTE_RATIO,
    }

    (OUT_DIR / "fig5_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    all_results = []

    for seed in SEEDS:
        print("\n" + "=" * 100)
        print(f"Training QL-CT, seed={seed}")
        print("=" * 100)
        all_results.append(train_ql_with_delay(seed))

        print("\n" + "=" * 100)
        print(f"Training DQN-CT, seed={seed}")
        print("=" * 100)
        all_results.append(train_dqn_with_delay(seed))

        print("\n" + "=" * 100)
        print(f"Training CTDDQN, seed={seed}")
        print("=" * 100)
        all_results.append(train_ctddqn_with_delay(seed))

    save_csv(all_results, OUT_DIR)

    plot_reward_curves(all_results, OUT_DIR / "fig5a_training_reward.png")
    plot_delay_curves(all_results, OUT_DIR / "fig5b_validation_delay.png")
    plot_two_panel(all_results, OUT_DIR / "fig5_reward_delay_2panel.png")

    print("\nDone.")
    print(f"Results saved to: {OUT_DIR.resolve()}")
    print(f"Reward figure: {OUT_DIR / 'fig5a_training_reward.png'}")
    print(f"Delay figure:  {OUT_DIR / 'fig5b_validation_delay.png'}")
    print(f"Two-panel fig: {OUT_DIR / 'fig5_reward_delay_2panel.png'}")


if __name__ == "__main__":
    main()
