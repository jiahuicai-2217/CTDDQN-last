# -*- coding: utf-8 -*-
"""
run_ctddqn_module_ablation_2panel.py

Purpose:
    Module-level ablation for CTDDQN.
    It fixes the network/resource configuration and only changes one key module at a time.

Figure:
    module_ablation_2panel.png
        (a) Penalized average end-to-end delay
        (b) Delay increase over Full CTDDQN

Why penalized delay:
    Reached and deadline-satisfied tasks use real end-to-end delay.
    Failed or deadline-violating tasks use PENALTY_FACTOR * deadline.
    This avoids unrealistically low delay when an ablated model only succeeds on easy cases.

Note:
    Axis labels are English by default to avoid Chinese font rendering problems.

Run:
    python run_ctddqn_module_ablation_2panel.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List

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

from sunshi_last_multiseed_revision import set_global_seed, link_delays
from fair_baseline_common import sample_pair, _valid_actions
from dynamic_env_utils_final import (
    DEFAULT_FINAL_CFG,
    patch_global_task_params,
    set_all_global_seed,
    build_dynamic_env,
    reset_episode_internal_flags,
)

from run_ctddqn_ablation_compute_sweep import (
    AblationVariant,
    AblationCTDDQNAgent,
    _patch_env_for_variant,
    _select_ablation_action,
    _manhattan,
)


# ============================================================
# 1. Experiment settings
# ============================================================

GRID_SIZE = 15
TRAIN_EPISODES = 3000          # paper: 3000 or 5000; quick debug: 300
EVAL_EPISODES = 100
MAX_STEPS = 120
PRINT_EVERY = 100

# paper: (0, 1, 2, 3, 4); quick debug: (0,)
SEEDS = (0, 1, 2, 3, 4)

# fixed two-tier computing setting
LOW_COMPUTE = 50.0
HIGH_COMPUTE = 100.0
HIGH_COMPUTE_RATIO = 0.25
COMPUTE_JITTER = 0.08

PENALTY_FACTOR = 2.0
OUT_DIR = Path("ctddqn_module_ablation_2panel_results")


# ============================================================
# 2. Ablation variants
# ============================================================

VARIANTS: List[AblationVariant] = [
    AblationVariant(
        name="Full-CTDDQN",
        label="Full",
        use_khop=True,
        use_unified_reward=True,
        use_action_mask=True,
        use_compute_action=True,
        use_compute_aware_replay=True,
        note="Full model.",
    ),
    AblationVariant(
        name="w/o-ComputeAction",
        label="w/o Compute",
        use_khop=True,
        use_unified_reward=True,
        use_action_mask=True,
        use_compute_action=False,
        use_compute_aware_replay=False,
        note="Remove compute action and keep routing actions only.",
    ),
    AblationVariant(
        name="w/o-Khop",
        label="w/o K-hop",
        use_khop=False,
        use_unified_reward=True,
        use_action_mask=True,
        use_compute_action=True,
        use_compute_aware_replay=True,
        note="Remove K-hop lookahead.",
    ),
    AblationVariant(
        name="w/o-UnifiedReward",
        label="w/o Reward",
        use_khop=True,
        use_unified_reward=False,
        use_action_mask=True,
        use_compute_action=True,
        use_compute_aware_replay=True,
        note="Remove unified reward shaping and keep only base reward.",
    ),
    AblationVariant(
        name="w/o-LegalMask",
        label="w/o Mask",
        use_khop=True,
        use_unified_reward=True,
        use_action_mask=False,
        use_compute_action=True,
        use_compute_aware_replay=True,
        note="Remove legal action mask.",
    ),
]
PLOT_ORDER = [v.name for v in VARIANTS]


# ============================================================
# 3. Utilities
# ============================================================

def configure_fixed_experiment(seed: int) -> None:
    """Fix all environment parameters for a clean module ablation."""
    DEFAULT_FINAL_CFG.grid_size = int(GRID_SIZE)
    DEFAULT_FINAL_CFG.low_compute = float(LOW_COMPUTE)
    DEFAULT_FINAL_CFG.high_compute = float(HIGH_COMPUTE)
    DEFAULT_FINAL_CFG.high_compute_ratio = float(HIGH_COMPUTE_RATIO)
    DEFAULT_FINAL_CFG.compute_jitter = float(COMPUTE_JITTER)

    # Compatible with older three-tier config: make mid equal to low.
    if hasattr(DEFAULT_FINAL_CFG, "mid_compute"):
        DEFAULT_FINAL_CFG.mid_compute = float(LOW_COMPUTE)

    patch_global_task_params(DEFAULT_FINAL_CFG)
    set_global_seed(seed)
    set_all_global_seed(seed)


def mean_std_ci(values, confidence: float = 0.95) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": np.nan, "std": np.nan, "ci": np.nan}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1:
        t_value = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1)) if stats is not None else 1.96
        ci = float(t_value * std / math.sqrt(n))
    else:
        ci = 0.0
    return {"n": n, "mean": mean, "std": std, "ci": ci}


def clean_name(name: str) -> str:
    bad = ['/', '\\', ' ', ':', '*', '?', '"', '<', '>', '|']
    out = str(name)
    for ch in bad:
        out = out.replace(ch, '_')
    return out


# ============================================================
# 4. Cleaner reward for reward ablation
# ============================================================

def build_ablation_reward(
    env,
    old_node: int,
    new_node: int,
    dest: int,
    visited_before: set,
    done: bool,
    comp_lat_step: float,
    link_lat_step: float,
    old_df: float,
    new_df: float,
    has_compute: bool,
    step_count: int,
    variant: AblationVariant,
) -> float:
    """
    Base reward is shared by all variants.
    Unified reward shaping is removed only for w/o-UnifiedReward.

    This is cleaner than directly using env.step() raw_reward, because raw_reward may
    already include part of the shaping logic.
    """
    # Base reward: reachability and basic loop/invalid-action control.
    reward = -0.05
    if new_node == old_node:
        reward -= 0.50
    if new_node in visited_before:
        reward -= 0.50
    if done and new_node == dest:
        reward += 5.00

    # Remove unified reward shaping.
    if not variant.use_unified_reward:
        return float(np.clip(reward, -6.0, 6.0))

    # Unified reward shaping: delay-oriented terms.
    old_md = _manhattan(env, old_node, dest)
    new_md = _manhattan(env, new_node, dest)
    reward += 0.20 * (old_md - new_md)

    reward -= 0.55 * float(link_lat_step) / 5.0
    reward -= 0.10 * float(comp_lat_step) / 5.0

    # Compute/compression benefit is tied to estimated remaining-delay reduction.
    if new_df < old_df:
        try:
            before_est = env.est_path_time(old_node, dest, old_df)
            after_est = env.est_path_time(new_node, dest, new_df)
            saving = max(0.0, float(before_est - after_est))
            reward += min(2.0, 1.5 * saving)
        except Exception:
            reward += 1.0
    elif variant.use_compute_action and (not has_compute) and old_df >= 0.99 and step_count >= 3:
        reward -= 0.25

    if step_count > 40:
        reward -= 0.18

    return float(np.clip(reward, -6.0, 7.0))


# ============================================================
# 5. Training
# ============================================================

def train_one_variant_v2(
    variant: AblationVariant,
    seed: int,
    episodes: int = TRAIN_EPISODES,
    max_steps: int = MAX_STEPS,
):
    configure_fixed_experiment(seed)
    agent = AblationCTDDQNAgent(variant=variant)
    rng = random.Random(seed)

    ep_returns, ep_steps, ep_losses = [], [], []

    for ep in range(int(episodes)):
        env = build_dynamic_env(
            grid_size=GRID_SIZE,
            seed=seed,
            episode_idx=ep // max(1, DEFAULT_FINAL_CFG.dynamic_update_interval),
            cfg=DEFAULT_FINAL_CFG,
        )
        env = _patch_env_for_variant(env, variant)
        reset_episode_internal_flags(env)

        start, dest = sample_pair(env, rng)
        cur = start
        visited = {start}
        has_compute = False
        compute_node = None
        data_factor = 1.0

        if not variant.use_compute_action:
            has_compute = True

        state = env.get_state(cur, dest, visited, 0, has_compute=has_compute, data_factor=data_factor)

        total_reward = 0.0
        total_loss = 0.0
        n_updates = 0

        for step in range(int(max_steps)):
            prev2 = getattr(env, "_prev2_node", None)
            if variant.use_action_mask:
                valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)
            else:
                valid = list(range(5))

            if not variant.use_compute_action:
                valid = [a for a in valid if int(a) != 4]
                if not valid:
                    valid = [0]

            action = _select_ablation_action(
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
            old_df = data_factor
            old_visited = set(visited)

            (
                next_state,
                raw_reward,
                done,
                cur,
                visited,
                has_compute_ret,
                compute_node_ret,
                comp_lat_step,
                link_lat_step,
                data_factor_ret,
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

            if variant.use_compute_action:
                has_compute = has_compute_ret
                compute_node = compute_node_ret
                data_factor = data_factor_ret
            else:
                has_compute = True
                compute_node = None
                data_factor = 1.0

            shaped_reward = build_ablation_reward(
                env=env,
                old_node=old_node,
                new_node=cur,
                dest=dest,
                visited_before=old_visited,
                done=done,
                comp_lat_step=comp_lat_step,
                link_lat_step=link_lat_step,
                old_df=old_df,
                new_df=data_factor,
                has_compute=has_compute,
                step_count=step,
                variant=variant,
            )

            prev2_next = getattr(env, "_prev2_node", None)
            if variant.use_action_mask:
                valid_next = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2_next)
            else:
                valid_next = list(range(5))

            if not variant.use_compute_action:
                valid_next = [a for a in valid_next if int(a) != 4]
                if not valid_next:
                    valid_next = [0]

            comp_flag = bool(
                variant.use_compute_action
                and (comp_lat_step > 0 or data_factor < old_df or int(action) == 4)
            )

            agent.remember(state, action, shaped_reward, next_state, done, valid_next, comp_flag=comp_flag)
            state = next_state
            total_reward += shaped_reward

            if len(agent.memory) >= agent.batch_size:
                total_loss += agent.replay()
                n_updates += 1

            if done:
                break

        ep_returns.append(float(total_reward))
        ep_steps.append(int(step + 1))
        ep_losses.append(float(total_loss / n_updates) if n_updates > 0 else np.nan)

        if (ep + 1) % PRINT_EVERY == 0 or ep == 0:
            print(
                f"[{variant.name}][seed={seed}] "
                f"ep={ep+1}/{episodes} "
                f"return={np.mean(ep_returns[-PRINT_EVERY:]):.3f} "
                f"eps={agent.epsilon:.4f}"
            )

    return agent, {"returns": ep_returns, "steps": ep_steps, "losses": ep_losses}


# ============================================================
# 6. Evaluation
# ============================================================

def evaluate_variant_delay(
    agent,
    variant: AblationVariant,
    seed: int,
    episodes: int = EVAL_EPISODES,
    max_steps: int = MAX_STEPS,
) -> Dict[str, Any]:
    configure_fixed_experiment(seed)
    eval_seed = 10000 + int(seed)
    rng = random.Random(eval_seed)

    deadline = float(DEFAULT_FINAL_CFG.deadline_s)
    penalty_delay = float(PENALTY_FACTOR * deadline)

    penalized_delays = []
    reached_delays = []
    success_delays = []
    reach_flags = []
    success_flags = []

    for ep in range(int(episodes)):
        env = build_dynamic_env(
            grid_size=GRID_SIZE,
            seed=eval_seed,
            episode_idx=ep,
            cfg=DEFAULT_FINAL_CFG,
        )
        env = _patch_env_for_variant(env, variant)
        reset_episode_internal_flags(env)

        start, dest = sample_pair(env, rng)
        cur = start
        visited = {start}
        has_compute = False
        compute_node = None
        data_factor = 1.0

        if not variant.use_compute_action:
            has_compute = True

        state = env.get_state(cur, dest, visited, 0, has_compute=has_compute, data_factor=data_factor)

        prop_s = 0.0
        tx_s = 0.0
        comp_s = 0.0
        reached = False

        for step in range(int(max_steps)):
            prev2 = getattr(env, "_prev2_node", None)
            if variant.use_action_mask:
                valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)
            else:
                valid = list(range(5))

            if not variant.use_compute_action:
                valid = [a for a in valid if int(a) != 4]
                if not valid:
                    valid = [0]

            action = _select_ablation_action(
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

            old_node = cur
            old_has = has_compute
            old_df = data_factor

            (
                next_state,
                raw_reward,
                done,
                cur,
                visited,
                has_compute_ret,
                compute_node_ret,
                comp_lat_step,
                link_lat_step,
                data_factor_ret,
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

            if (old_node, cur) in env.link_meta and cur != old_node:
                pr, tx, _ = link_delays(env, old_node, cur, old_has, old_df)
                prop_s += float(pr)
                tx_s += float(tx)

            if variant.use_compute_action:
                has_compute = has_compute_ret
                compute_node = compute_node_ret
                data_factor = data_factor_ret
            else:
                has_compute = True
                compute_node = None
                data_factor = 1.0

            if comp_lat_step > 0 and variant.use_compute_action:
                comp_s += float(comp_lat_step)

            state = next_state

            if done:
                reached = (cur == dest)
                break

        total_delay = float(prop_s + tx_s + comp_s)
        success = bool(reached and total_delay <= deadline)

        reach_flags.append(1 if reached else 0)
        success_flags.append(1 if success else 0)

        if reached:
            reached_delays.append(total_delay)

        if success:
            success_delays.append(total_delay)
            penalized_delays.append(total_delay)
        else:
            penalized_delays.append(penalty_delay)

    return {
        "variant": variant.name,
        "label": variant.label,
        "run_seed": int(seed),
        "episodes": int(episodes),
        "train_episodes": int(TRAIN_EPISODES),
        "penalized_delay": float(np.mean(penalized_delays)) if penalized_delays else np.nan,
        "reached_delay": float(np.mean(reached_delays)) if reached_delays else np.nan,
        "success_delay": float(np.mean(success_delays)) if success_delays else np.nan,
        "reach_rate": float(np.mean(reach_flags)) if reach_flags else 0.0,
        "success_rate": float(np.mean(success_flags)) if success_flags else 0.0,
        "deadline_s": float(deadline),
        "penalty_delay": float(penalty_delay),
        "note": variant.note,
    }


# ============================================================
# 7. Summary and plotting
# ============================================================

def summarize_results(raw_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for variant, g in raw_df.groupby("variant"):
        st = mean_std_ci(g["penalized_delay"].values)
        first = g.iloc[0]
        rows.append({
            "variant": variant,
            "label": first["label"],
            "n_seeds": int(st["n"]),
            "delay_mean": st["mean"],
            "delay_std": st["std"],
            "delay_ci": st["ci"],
            "reached_delay_mean": float(np.nanmean(g["reached_delay"].values)),
            "success_delay_mean": float(np.nanmean(g["success_delay"].values)),
            "success_rate_mean": float(np.nanmean(g["success_rate"].values)),
            "reach_rate_mean": float(np.nanmean(g["reach_rate"].values)),
            "note": first["note"],
        })
    df = pd.DataFrame(rows)
    order_map = {name: i for i, name in enumerate(PLOT_ORDER)}
    df["order"] = df["variant"].map(order_map)
    df = df.sort_values("order").reset_index(drop=True)

    full_delay = float(df.loc[df["variant"] == "Full-CTDDQN", "delay_mean"].iloc[0])
    df["relative_increase_pct"] = (df["delay_mean"] - full_delay) / max(1e-9, full_delay) * 100.0
    df["relative_increase_ci_pct"] = df["delay_ci"] / max(1e-9, full_delay) * 100.0
    return df.drop(columns=["order"])


def plot_2panel(summary_df: pd.DataFrame, out_png: Path) -> None:
    labels = summary_df["label"].tolist()
    x = np.arange(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), dpi=300)

    ax = axes[0]
    ax.bar(x, summary_df["delay_mean"].to_numpy(dtype=float),
           yerr=summary_df["delay_ci"].to_numpy(dtype=float), capsize=5, width=0.58)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("Penalized average end-to-end delay (s)")
    ax.set_xlabel("Ablation variant")
    ax.set_title("(a) End-to-end delay")
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    ax.bar(x, summary_df["relative_increase_pct"].to_numpy(dtype=float),
           yerr=summary_df["relative_increase_ci_pct"].to_numpy(dtype=float), capsize=5, width=0.58)
    ax.axhline(0.0, linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20)
    ax.set_ylabel("Delay increase over Full CTDDQN (%)")
    ax.set_xlabel("Ablation variant")
    ax.set_title("(b) Relative degradation")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close()


# ============================================================
# 8. Main
# ============================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = {
        "grid_size": GRID_SIZE,
        "train_episodes": TRAIN_EPISODES,
        "eval_episodes": EVAL_EPISODES,
        "max_steps": MAX_STEPS,
        "seeds": list(SEEDS),
        "low_compute": LOW_COMPUTE,
        "high_compute": HIGH_COMPUTE,
        "high_compute_ratio": HIGH_COMPUTE_RATIO,
        "compute_jitter": COMPUTE_JITTER,
        "penalty_factor": PENALTY_FACTOR,
        "deadline_s": float(DEFAULT_FINAL_CFG.deadline_s),
        "variants": [v.__dict__ for v in VARIANTS],
    }
    (OUT_DIR / "module_ablation_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    raw_rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            print("\n" + "=" * 100)
            print(f"Module ablation | variant={variant.name} | seed={seed}")
            print("=" * 100)

            agent, hist = train_one_variant_v2(
                variant=variant,
                seed=seed,
                episodes=TRAIN_EPISODES,
                max_steps=MAX_STEPS,
            )
            metrics = evaluate_variant_delay(agent, variant, seed, EVAL_EPISODES, MAX_STEPS)
            raw_rows.append(metrics)

            np.savez(
                OUT_DIR / f"history_{clean_name(variant.name)}_seed{seed}.npz",
                returns=np.asarray(hist["returns"], dtype=float),
                steps=np.asarray(hist["steps"], dtype=float),
                losses=np.asarray(hist["losses"], dtype=float),
            )
            pd.DataFrame(raw_rows).to_csv(
                OUT_DIR / "module_ablation_raw_partial.csv", index=False, encoding="utf-8-sig"
            )

    raw_df = pd.DataFrame(raw_rows)
    raw_csv = OUT_DIR / "module_ablation_raw.csv"
    raw_df.to_csv(raw_csv, index=False, encoding="utf-8-sig")

    summary_df = summarize_results(raw_df)
    summary_csv = OUT_DIR / "module_ablation_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    try:
        with pd.ExcelWriter(OUT_DIR / "module_ablation_results.xlsx") as writer:
            raw_df.to_excel(writer, sheet_name="raw", index=False)
            summary_df.to_excel(writer, sheet_name="summary", index=False)
    except Exception as e:
        print(f"Excel save failed; CSV files are already saved. Reason: {e}")

    fig_path = OUT_DIR / "module_ablation_2panel.png"
    plot_2panel(summary_df, fig_path)

    print("\nFinished module ablation.")
    print(f"Raw CSV:     {raw_csv}")
    print(f"Summary CSV: {summary_csv}")
    print(f"Figure:      {fig_path}")
    print("\nSummary:")
    print(summary_df[["variant", "delay_mean", "delay_std", "delay_ci", "relative_increase_pct"]])


if __name__ == "__main__":
    main()
