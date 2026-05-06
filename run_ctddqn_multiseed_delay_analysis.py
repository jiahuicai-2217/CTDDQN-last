# -*- coding: utf-8 -*-
"""
run_ctdqn_multiseed_delay_analysis.py

用途：
1）回应“seed=0 单次训练不足”的审稿意见：
   - 对 CTDQN/CTDDQN 进行多随机种子独立重复实验；
   - 输出每个 seed 的最终成功率、端到端时延、收敛回合等；
   - 计算均值、标准差、95%置信区间；
   - 绘制误差棒图和多随机种子均值±95%CI曲线。

2）回应“累计奖励不能直接等价于端到端时延”的审稿意见：
   - 在训练过程中同步记录真实端到端时延；
   - 每隔若干训练回合进行一次固定评估，得到验证时延曲线；
   - 论文中可用“时延随训练轮次演化曲线”与 reward 曲线共同说明收敛。

放置位置：
    将本文件放到与你现有代码同一目录下运行。

依赖文件：
    sunshi_last_multiseed_revision.py
    fair_baseline_common.py
    dynamic_env_utils_final.py
    dynamic_eval_utils_final.py
    CTDDQN_dynamic_final.py

运行方式：
    python run_ctdqn_multiseed_delay_analysis.py
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

# 中文显示设置
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

try:
    from scipy import stats
except Exception:
    stats = None

from sunshi_last_multiseed_revision import set_global_seed, link_delays
from fair_baseline_common import sample_pair, _valid_actions
from dynamic_env_utils_final import (
    build_dynamic_env,
    reset_episode_internal_flags,
    DEFAULT_FINAL_CFG,
    patch_global_task_params,
)
from dynamic_eval_utils_final import evaluate_agent_deadline
from CTDDQN_dynamic_final import (
    CTDDQNFinalAgent,
    _select_ctddqn_action,
    _shape_reward,
)


# =========================
# 1. 实验参数
# =========================
GRID_SIZE = 15
SEEDS = [0, 1, 2, 3, 4]          # 论文建议至少5个独立随机种子；算力允许可改成10个
TRAIN_EPISODES = 5000
EVAL_EPISODES_FINAL = 100        # 每个seed训练完成后的最终评估任务数
EVAL_EPISODES_CURVE = 30         # 训练过程中每个评估点的任务数；越大越稳但越慢
EVAL_INTERVAL = 100              # 每隔多少训练回合记录一次验证时延
MAX_STEPS = 120
SMOOTH_WINDOW = 50               # 训练曲线滑动平均窗口
OUT_DIR = Path("ctdqn_multiseed_delay_results")


# =========================
# 2. 统计与绘图工具
# =========================
def mean_std_ci(values, confidence: float = 0.95) -> Dict[str, float]:
    """返回 n/mean/std/95%CI。"""
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "std": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
            "ci_half_width": np.nan,
        }

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    if n > 1:
        if stats is not None:
            t_value = float(stats.t.ppf((1 + confidence) / 2.0, df=n - 1))
        else:
            # 没安装 scipy 时使用近似值
            t_value = 1.96
        half = float(t_value * std / math.sqrt(n))
    else:
        half = 0.0

    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci_low": mean - half,
        "ci_high": mean + half,
        "ci_half_width": half,
    }


def moving_average_nan(values, window: int = 50) -> np.ndarray:
    """NaN-safe 滑动平均。"""
    arr = np.asarray(values, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    window = max(1, int(window))

    last_valid = np.nan
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        seg = arr[lo : i + 1]
        valid = seg[np.isfinite(seg)]
        if valid.size > 0:
            last_valid = float(np.mean(valid))
            out[i] = last_valid
        else:
            out[i] = last_valid
    return out


def curve_mean_ci(curves: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """对多个seed曲线计算均值和95%CI半宽。"""
    if not curves:
        return np.array([]), np.array([]), np.array([])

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
    return mean, mean - half, mean + half


def plot_mean_ci(x, curves, ylabel, title, out_png, smooth=False, smooth_window=50):
    """绘制多seed均值±95%CI曲线。"""
    if not curves:
        return

    processed = []
    for c in curves:
        c = np.asarray(c, dtype=np.float64)
        if smooth:
            c = moving_average_nan(c, smooth_window)
        processed.append(c)

    mean, low, high = curve_mean_ci(processed)
    x = np.asarray(x[: len(mean)])

    plt.figure(figsize=(8, 5.2), dpi=300)
    plt.plot(x, mean, linewidth=2.0, label="均值")
    plt.fill_between(x, low, high, alpha=0.22, label="95%置信区间")
    plt.xlabel("训练回合")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()
    print(f"已保存：{out_png}")


def calc_delay_convergence_episode(
    eval_episodes_axis: List[int],
    val_delay_curve: List[float],
    tolerance: float = 0.05,
    patience_points: int = 3,
) -> int:
    """
    基于验证时延定义收敛轮次：
    从某个评估点开始，验证时延进入最终稳定时延的 (1+tolerance) 范围内，
    并连续保持 patience_points 个评估点，则认为该点对应回合为时延收敛回合。
    """
    y = np.asarray(val_delay_curve, dtype=np.float64)
    x = np.asarray(eval_episodes_axis, dtype=np.int64)
    valid = np.isfinite(y)

    if valid.sum() < max(3, patience_points):
        return int(x[-1]) if len(x) else TRAIN_EPISODES

    # 用最后若干个有效点均值作为最终稳定时延
    valid_y = y[valid]
    final_k = min(5, len(valid_y))
    final_ref = float(np.mean(valid_y[-final_k:]))
    threshold = final_ref * (1.0 + tolerance)

    for i in range(0, len(y) - patience_points + 1):
        seg = y[i : i + patience_points]
        if np.all(np.isfinite(seg)) and np.all(seg <= threshold):
            return int(x[i])
    return int(x[-1])


# =========================
# 3. 评估动作函数
# =========================
def ctdqn_eval_action_fn(agent, env, state, valid, current_node, dest, has_compute, data_factor):
    """评估阶段使用贪心动作，并保留CTDQN中的计算卸载收益判断。"""
    return _select_ctddqn_action(
        agent,
        env,
        state,
        valid,
        current_node,
        dest,
        has_compute,
        data_factor,
        step_count=0,
        training=False,
    )


# =========================
# 4. 单个 seed 的训练：新增真实时延记录
# =========================
def train_one_seed_with_delay_curve(
    seed: int,
    grid_size: int = GRID_SIZE,
    episodes: int = TRAIN_EPISODES,
    eval_interval: int = EVAL_INTERVAL,
    eval_episodes_curve: int = EVAL_EPISODES_CURVE,
    max_steps: int = MAX_STEPS,
    print_every: int = 100,
    out_dir: Path = OUT_DIR,
):
    """
    训练一个seed，并同时记录：
    - 每回合累计奖励 returns
    - 每回合训练真实时延 train_delay_penalized
    - 每回合是否到达 episode_reach
    - 每隔 eval_interval 的验证时延 val_delay_curve
    """
    cfg = DEFAULT_FINAL_CFG
    cfg.grid_size = int(grid_size)
    cfg.seed = int(seed)

    patch_global_task_params(cfg)
    set_global_seed(seed)

    seed_dir = out_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    agent = CTDDQNFinalAgent()
    rng = random.Random(seed)

    ep_returns: List[float] = []
    ep_losses: List[float] = []
    ep_steps: List[int] = []
    ep_reach: List[int] = []

    # 训练过程中记录真实时延
    train_delay_reached: List[float] = []      # 只在到达时记录真实时延，未到达记NaN
    train_delay_penalized: List[float] = []    # 未到达/失败按2倍deadline惩罚，便于画完整曲线
    train_prop: List[float] = []
    train_tx: List[float] = []
    train_comp: List[float] = []

    # 训练过程中的验证曲线
    eval_axis: List[int] = []
    val_delay_curve: List[float] = []
    val_success_curve: List[float] = []
    val_reach_curve: List[float] = []
    val_compute_curve: List[float] = []

    for ep in range(int(episodes)):
        # 每个episode使用动态环境快照
        env = build_dynamic_env(
            grid_size=grid_size,
            seed=seed,
            episode_idx=ep // max(1, cfg.dynamic_update_interval),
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
        reached = False

        prop_s = 0.0
        tx_s = 0.0
        comp_s = 0.0

        for step in range(int(max_steps)):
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
                total_episodes=episodes,
            )

            old_node = cur
            old_has = has_compute
            old_df = data_factor
            old_visited = set(visited)

            (
                next_state,
                raw_reward,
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

            # 真实时延拆分：传播时延 + 传输时延 + 计算时延
            if (old_node, cur) in env.link_meta and cur != old_node:
                pr, tx, _ = link_delays(env, old_node, cur, old_has, old_df)
                prop_s += float(pr)
                tx_s += float(tx)

            if comp_lat_step > 0 and has_compute:
                comp_s += float(comp_lat_step)

            shaped_reward = _shape_reward(
                env,
                old_node,
                cur,
                dest,
                old_visited,
                raw_reward,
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

            agent.remember(
                state,
                int(action),
                shaped_reward,
                next_state,
                done,
                valid_next,
                comp_flag=comp_flag,
            )

            state = next_state
            total_reward += float(shaped_reward)

            if len(agent.memory) >= agent.batch_size:
                loss_value = agent.replay()
                total_loss += float(loss_value)
                n_updates += 1

            if done:
                reached = (cur == dest)
                break

        total_delay = prop_s + tx_s + comp_s

        ep_returns.append(float(total_reward))
        ep_losses.append(float(total_loss / n_updates) if n_updates else np.nan)
        ep_steps.append(int(step + 1))
        ep_reach.append(1 if reached else 0)

        train_prop.append(float(prop_s))
        train_tx.append(float(tx_s))
        train_comp.append(float(comp_s))
        train_delay_reached.append(float(total_delay) if reached else np.nan)

        # 未到达任务按2倍deadline惩罚，避免只统计成功样本导致曲线偏乐观
        penalty_delay = float(cfg.deadline_s) * 2.0
        train_delay_penalized.append(float(total_delay) if reached else penalty_delay)

        if (ep + 1) % print_every == 0 or ep == 0:
            recent_return = np.mean(ep_returns[-print_every:])
            recent_reach = np.mean(ep_reach[-min(100, len(ep_reach)) :])
            recent_delay = np.nanmean(train_delay_penalized[-print_every:])
            print(
                f"[CTDQN][seed={seed}] ep={ep+1}/{episodes} "
                f"return={recent_return:.3f} reach100={recent_reach:.3f} "
                f"train_delay={recent_delay:.4f}s eps={agent.epsilon:.4f}"
            )

        # 周期性验证：这是论文中最推荐画的“时延随训练回合演化曲线”
        if (ep + 1) % eval_interval == 0 or (ep + 1) == episodes:
            metrics = evaluate_agent_deadline(
                agent,
                ctdqn_eval_action_fn,
                grid_size=grid_size,
                episodes=eval_episodes_curve,
                eval_seed=50000 + 1000 * int(seed) + int(ep + 1),
                max_steps=max_steps,
                deadline=cfg.deadline_s,
                dynamic_per_episode=True,
                name="CTDQN",
            )
            eval_axis.append(int(ep + 1))
            val_delay_curve.append(float(metrics["avg_total"]))
            val_success_curve.append(float(metrics["success_rate"]))
            val_reach_curve.append(float(metrics["reach_rate"]))
            val_compute_curve.append(float(metrics["compute_rate"]))

    # 训练完成后的正式评估：用于最终表格与误差棒
    final_metrics = evaluate_agent_deadline(
        agent,
        ctdqn_eval_action_fn,
        grid_size=grid_size,
        episodes=EVAL_EPISODES_FINAL,
        eval_seed=10000 + int(seed),
        max_steps=max_steps,
        deadline=cfg.deadline_s,
        dynamic_per_episode=True,
        name="CTDQN",
    )

    delay_conv_ep = calc_delay_convergence_episode(
        eval_axis,
        val_delay_curve,
        tolerance=0.05,
        patience_points=3,
    )

    # 也给出成功率稳定轮次，作为辅助收敛指标
    success_conv_ep = int(episodes)
    for i in range(len(val_success_curve)):
        seg = val_success_curve[i : i + 3]
        if len(seg) == 3 and np.all(np.asarray(seg) >= 0.90):
            success_conv_ep = int(eval_axis[i])
            break

    history = {
        "seed": int(seed),
        "returns": ep_returns,
        "losses": ep_losses,
        "steps": ep_steps,
        "episode_reach": ep_reach,
        "train_delay_reached": train_delay_reached,
        "train_delay_penalized": train_delay_penalized,
        "train_prop": train_prop,
        "train_tx": train_tx,
        "train_comp": train_comp,
        "eval_axis": eval_axis,
        "val_delay_curve": val_delay_curve,
        "val_success_curve": val_success_curve,
        "val_reach_curve": val_reach_curve,
        "val_compute_curve": val_compute_curve,
        "delay_convergence_episode": int(delay_conv_ep),
        "success_convergence_episode": int(success_conv_ep),
        "final_return_mean_last100": float(np.mean(ep_returns[-100:])),
        "final_train_delay_mean_last100": float(np.nanmean(train_delay_penalized[-100:])),
    }

    row = {
        "seed": int(seed),
        "delay_convergence_episode": int(delay_conv_ep),
        "success_convergence_episode": int(success_conv_ep),
        "final_return_mean_last100": history["final_return_mean_last100"],
        "final_train_delay_mean_last100": history["final_train_delay_mean_last100"],
        "final_success_rate": float(final_metrics["success_rate"]),
        "final_reach_rate": float(final_metrics["reach_rate"]),
        "final_avg_total_delay": float(final_metrics["avg_total"]),
        "final_avg_prop": float(final_metrics["avg_prop"]),
        "final_avg_tx": float(final_metrics["avg_tx"]),
        "final_avg_comp": float(final_metrics["avg_comp"]),
        "final_avg_hops": float(final_metrics["avg_hops"]),
        "final_compute_rate": float(final_metrics["compute_rate"]),
        "deadline_s": float(final_metrics["deadline_s"]),
    }

    # 保存每个seed历史
    (seed_dir / "history.json").write_text(
        json.dumps(history, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (seed_dir / "final_metrics.json").write_text(
        json.dumps(row, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return row, history


# =========================
# 5. 多随机种子主函数
# =========================
def run_multiseed_ctdqn_delay_analysis():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = DEFAULT_FINAL_CFG
    cfg.grid_size = GRID_SIZE
    patch_global_task_params(cfg)

    # 保存实验配置，便于论文复现
    config = asdict(cfg)
    config.update(
        {
            "seeds": SEEDS,
            "train_episodes": TRAIN_EPISODES,
            "eval_episodes_final": EVAL_EPISODES_FINAL,
            "eval_episodes_curve": EVAL_EPISODES_CURVE,
            "eval_interval": EVAL_INTERVAL,
            "max_steps": MAX_STEPS,
            "smooth_window": SMOOTH_WINDOW,
        }
    )
    (OUT_DIR / "experiment_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    rows = []
    histories = []

    for seed in SEEDS:
        print("\n" + "=" * 90)
        print(f"开始 CTDQN 多随机种子实验：seed={seed}")
        print("=" * 90)
        row, hist = train_one_seed_with_delay_curve(
            seed=seed,
            grid_size=GRID_SIZE,
            episodes=TRAIN_EPISODES,
            eval_interval=EVAL_INTERVAL,
            eval_episodes_curve=EVAL_EPISODES_CURVE,
            max_steps=MAX_STEPS,
            out_dir=OUT_DIR,
        )
        rows.append(row)
        histories.append(hist)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "ctdqn_multiseed_metrics.csv", index=False, encoding="utf-8-sig")

    # 汇总统计：均值、标准差、95%CI
    summary = {}
    for col in df.columns:
        if col == "seed":
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            summary[col] = mean_std_ci(df[col].values)

    (OUT_DIR / "ctdqn_multiseed_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # =========================
    # 6. 曲线绘制
    # =========================
    # 6.1 训练过程：惩罚式端到端时延曲线
    train_delay_curves = [np.asarray(h["train_delay_penalized"], dtype=np.float64) for h in histories]
    x_train = np.arange(1, min(len(c) for c in train_delay_curves) + 1)
    plot_mean_ci(
        x_train,
        train_delay_curves,
        ylabel="端到端时延 / s",
        title="CTDQN训练过程中端到端时延演化（均值±95%CI）",
        out_png=OUT_DIR / "ctdqn_train_delay_mean_ci.png",
        smooth=True,
        smooth_window=SMOOTH_WINDOW,
    )

    # 6.2 验证过程：每隔EVAL_INTERVAL回合评估一次
    val_delay_curves = [np.asarray(h["val_delay_curve"], dtype=np.float64) for h in histories]
    x_eval = np.asarray(histories[0]["eval_axis"], dtype=np.int64)
    plot_mean_ci(
        x_eval,
        val_delay_curves,
        ylabel="验证端到端时延 / s",
        title="CTDQN验证时延随训练回合演化（均值±95%CI）",
        out_png=OUT_DIR / "ctdqn_val_delay_mean_ci.png",
        smooth=False,
    )

    # 6.3 累计奖励曲线：作为代理训练信号展示
    reward_curves = [np.asarray(h["returns"], dtype=np.float64) for h in histories]
    plot_mean_ci(
        x_train,
        reward_curves,
        ylabel="累计奖励",
        title="CTDQN累计奖励演化（均值±95%CI）",
        out_png=OUT_DIR / "ctdqn_return_mean_ci.png",
        smooth=True,
        smooth_window=SMOOTH_WINDOW,
    )

    # 6.4 验证成功率曲线
    val_success_curves = [np.asarray(h["val_success_curve"], dtype=np.float64) for h in histories]
    plot_mean_ci(
        x_eval,
        val_success_curves,
        ylabel="服务成功率",
        title="CTDQN服务成功率随训练回合演化（均值±95%CI）",
        out_png=OUT_DIR / "ctdqn_val_success_mean_ci.png",
        smooth=False,
    )

    # 6.5 主要最终指标误差棒
    metric_specs = [
        ("final_avg_total_delay", "最终端到端时延 / s"),
        ("final_success_rate", "最终服务成功率"),
        ("delay_convergence_episode", "时延收敛回合"),
        ("final_return_mean_last100", "后100回合平均累计奖励"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), dpi=300)
    axes = axes.flatten()
    for ax, (col, title) in zip(axes, metric_specs):
        info = mean_std_ci(df[col].values)
        ax.bar([0], [info["mean"]], yerr=[info["ci_half_width"]], capsize=8, width=0.42)
        ax.set_xticks([0])
        ax.set_xticklabels(["CTDQN"])
        ax.set_title(title)
        ax.grid(True, axis="y", alpha=0.25)
        # 在图上标出 mean±std，便于读图
        ax.text(
            0,
            info["mean"],
            f"均值={info['mean']:.4f}\n标准差={info['std']:.4f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    plt.tight_layout()
    plt.savefig(OUT_DIR / "ctdqn_final_metrics_errorbar.png", dpi=300)
    plt.close()
    print(f"已保存：{OUT_DIR / 'ctdqn_final_metrics_errorbar.png'}")

    print("\n" + "=" * 90)
    print("CTDQN 多随机种子统计结果摘要")
    print("=" * 90)
    key_cols = [
        "final_avg_total_delay",
        "final_success_rate",
        "delay_convergence_episode",
        "final_return_mean_last100",
    ]
    for col in key_cols:
        info = summary[col]
        print(
            f"{col}: mean={info['mean']:.6f}, std={info['std']:.6f}, "
            f"95%CI=[{info['ci_low']:.6f}, {info['ci_high']:.6f}]"
        )

    print(f"\n全部结果已保存到：{OUT_DIR.resolve()}")
    return df, summary, histories


if __name__ == "__main__":
    run_multiseed_ctdqn_delay_analysis()
