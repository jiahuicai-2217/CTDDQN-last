# -*- coding: utf-8 -*-
"""
run_ctddqn_ablation_v2_fixed.py

更适合论文使用的 CTDDQN 消融实验脚本。

相较原 run_ctddqn_ablation_compute_sweep.py 的主要改进：
1. 默认做固定 Cmax 下的模块消融，而不是把“消融”和“算力扫描”混在一张图里；
2. 默认使用多随机种子，输出 mean/std/95%CI；
3. 新增 penalized_delay：失败或超时任务按 2*deadline 计入，避免“只统计到达样本”导致低成功率算法时延虚低；
4. 支持两档算力设置：高算力卫星占 25%，低算力卫星占 75%；
5. 将 Cmax 敏感性实验作为可选补充，只建议画 Full / w-o-Khop / w-o-ComputeAction 三条曲线。

运行：
    python run_ctddqn_ablation_v2_fixed.py

依赖：
    run_ctddqn_ablation_compute_sweep.py
    dynamic_env_utils_final.py
    fair_baseline_common.py
    sunshi_last_multiseed_revision.py
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Dict, List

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

from fair_baseline_common import sample_pair, _valid_actions
from sunshi_last_multiseed_revision import set_global_seed, link_delays
from dynamic_env_utils_final import (
    DEFAULT_FINAL_CFG,
    patch_global_task_params,
    set_all_global_seed,
    build_dynamic_env,
    reset_episode_internal_flags,
)

# 复用你原脚本中的 agent、variant、训练逻辑和动作选择逻辑
from run_ctddqn_ablation_compute_sweep import (
    AblationVariant,
    train_one_variant,
    _patch_env_for_variant,
    _select_ablation_action,
)


# =========================
# 1. 实验配置
# =========================

GRID_SIZE = 15
TRAIN_EPISODES = 3000          # 正式论文可改成 5000
EVAL_EPISODES = 100
MAX_STEPS = 120

# 正式建议至少 5 个随机种子
SEEDS = (0, 1, 2, 3, 4)

# 固定算力下做模块消融，建议和主实验参数一致
DEFAULT_CMAX = 100.0

# 两档算力配置
LOW_COMPUTE = 50.0
HIGH_COMPUTE_RATIO = 0.25
COMPUTE_JITTER = 0.08

# 可选：做 Cmax 敏感性实验时使用
HIGH_COMPUTE_LEVELS = (50, 75, 100, 125, 150, 200)

OUT_DIR = Path("ctddqn_ablation_v2_results")


# =========================
# 2. 消融变体
# =========================

def build_paper_variants(include_legal_mask: bool = False) -> List[AblationVariant]:
    """
    建议论文主消融只放前 4 个：
    - Full
    - w/o-Khop
    - w/o-ComputeAction
    - w/o-ComputeReplay

    w/o-LegalMask 会导致大量非法动作和低成功率，更适合放“安全约束必要性分析”，不建议和普通模块消融画在一起。
    w/o-UnifiedReward 当前与环境原始奖励存在耦合，结论容易不稳定，建议暂不作为核心消融。
    """
    variants = [
        AblationVariant(
            name="Full-CTDDQN",
            label="完整模型",
            use_khop=True,
            use_unified_reward=True,
            use_action_mask=True,
            use_compute_action=True,
            use_compute_aware_replay=True,
            note="完整模型：K-hop前瞻+统一回报整形+合法动作约束+计算动作+计算样本强化",
        ),
        AblationVariant(
            name="w/o-Khop",
            label="无K-hop前瞻",
            use_khop=False,
            use_unified_reward=True,
            use_action_mask=True,
            use_compute_action=True,
            use_compute_aware_replay=True,
            note="仅允许当前节点本地计算收益估计，不进行K-hop候选计算节点搜索",
        ),
        AblationVariant(
            name="w/o-ComputeAction",
            label="无计算动作",
            use_khop=True,
            use_unified_reward=True,
            use_action_mask=True,
            use_compute_action=False,
            use_compute_aware_replay=False,
            note="去除并行计算动作，只保留路由动作0~3，可作为路由基线",
        ),
        AblationVariant(
            name="w/o-ComputeReplay",
            label="无计算样本强化",
            use_khop=True,
            use_unified_reward=True,
            use_action_mask=True,
            use_compute_action=True,
            use_compute_aware_replay=False,
            note="去除计算相关样本过采样，用于观察学习稳定性和早期收敛差异",
        ),
    ]

    if include_legal_mask:
        variants.append(
            AblationVariant(
                name="w/o-LegalMask",
                label="无法动作约束",
                use_khop=True,
                use_unified_reward=True,
                use_action_mask=False,
                use_compute_action=True,
                use_compute_aware_replay=True,
                note="去除合法动作约束，动作空间始终为0~4；该设置主要用于说明动作约束必要性",
            )
        )

    return variants


PAPER_VARIANTS = build_paper_variants(include_legal_mask=False)
SENSITIVITY_VARIANT_NAMES = {"Full-CTDDQN", "w/o-Khop", "w/o-ComputeAction"}


# =========================
# 3. 工具函数
# =========================

def set_two_tier_compute_config(cmax: float) -> None:
    """
    强制使用两档算力：
    - 低算力：LOW_COMPUTE，占 75%
    - 高算力：cmax，占 25%

    兼容旧版 dynamic_env_utils_final：
    如果其中仍保留 mid_compute，则将 mid_compute 设置为 low_compute，
    这样除高算力卫星外，其余卫星全部等效为低算力。
    """
    DEFAULT_FINAL_CFG.grid_size = int(GRID_SIZE)
    DEFAULT_FINAL_CFG.low_compute = float(LOW_COMPUTE)
    DEFAULT_FINAL_CFG.high_compute = float(cmax)
    DEFAULT_FINAL_CFG.high_compute_ratio = float(HIGH_COMPUTE_RATIO)
    DEFAULT_FINAL_CFG.compute_jitter = float(COMPUTE_JITTER)

    # 兼容旧的三档配置：把 mid_compute 也设成 low_compute，实际就只剩高/低两档
    if hasattr(DEFAULT_FINAL_CFG, "mid_compute"):
        DEFAULT_FINAL_CFG.mid_compute = float(LOW_COMPUTE)

    patch_global_task_params(DEFAULT_FINAL_CFG)


def mean_std_ci(values, confidence: float = 0.95) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    if n == 0:
        return {"n": 0, "mean": np.nan, "std": np.nan, "ci_half": np.nan}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n > 1:
        t = float(stats.t.ppf((1 + confidence) / 2.0, df=n - 1)) if stats is not None else 1.96
        ci_half = float(t * std / math.sqrt(n))
    else:
        ci_half = 0.0
    return {"n": n, "mean": mean, "std": std, "ci_half": ci_half}


def summarize_with_ci(raw_df: pd.DataFrame, group_cols: List[str]) -> pd.DataFrame:
    numeric_cols = [
        "success_rate",
        "reach_rate",
        "avg_success_delay",
        "avg_reached_delay",
        "avg_penalized_delay",
        "avg_prop",
        "avg_tx",
        "avg_comp",
        "avg_hops",
        "compute_rate",
    ]

    rows = []
    for keys, g in raw_df.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row = {col: val for col, val in zip(group_cols, keys)}
        row["n_seeds"] = int(g["run_seed"].nunique()) if "run_seed" in g.columns else int(len(g))

        for col in numeric_cols:
            st = mean_std_ci(pd.to_numeric(g[col], errors="coerce").dropna().values)
            row[f"{col}_mean"] = st["mean"]
            row[f"{col}_std"] = st["std"]
            row[f"{col}_ci"] = st["ci_half"]

        # 复制描述字段
        first = g.iloc[0]
        for extra in ["label", "note", "use_khop", "use_unified_reward", "use_action_mask",
                      "use_compute_action", "use_compute_aware_replay"]:
            if extra in g.columns:
                row[extra] = first[extra]
        rows.append(row)

    return pd.DataFrame(rows).reset_index(drop=True)


# =========================
# 4. 改进评估：加入 penalized_delay
# =========================

def evaluate_variant_penalized(
    agent,
    variant: AblationVariant,
    cmax: float,
    grid_size: int = GRID_SIZE,
    episodes: int = EVAL_EPISODES,
    eval_seed: int = 2026,
    max_steps: int = MAX_STEPS,
    penalty_factor: float = 2.0,
) -> Dict:
    """
    改进评估：
    - avg_reached_delay：只统计成功到达目的节点的任务时延，与原 avg_total 类似；
    - avg_success_delay：只统计满足 deadline 的成功任务时延；
    - avg_penalized_delay：失败、未到达、超过 deadline 的任务按 penalty_factor*deadline 计入；
      论文中建议优先使用该指标做消融图，避免低成功率算法因为只完成简单任务而显示出虚低时延。
    """
    set_two_tier_compute_config(cmax)
    set_global_seed(eval_seed)
    set_all_global_seed(eval_seed)

    deadline = float(DEFAULT_FINAL_CFG.deadline_s)
    penalty_delay = float(penalty_factor * deadline)

    rng = random.Random(eval_seed)

    reached_flags, success_flags, compute_flags = [], [], []
    reached_delays, success_delays, penalized_delays = [], [], []
    props, txs, comps, hops = [], [], [], []

    for ep in range(int(episodes)):
        env = build_dynamic_env(grid_size=grid_size, seed=eval_seed, episode_idx=ep, cfg=DEFAULT_FINAL_CFG)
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
        computed = False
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
                step_count=step,
                training=False,
            )

            old_node = cur
            old_has = has_compute
            old_df = data_factor

            (
                next_state,
                reward,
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
                computed = True

            state = next_state

            if done:
                reached = (cur == dest)
                break

        total_delay = float(prop_s + tx_s + comp_s)
        success = bool(reached and total_delay <= deadline)

        reached_flags.append(1 if reached else 0)
        success_flags.append(1 if success else 0)
        compute_flags.append(1 if computed else 0)

        if reached:
            reached_delays.append(total_delay)
            props.append(prop_s)
            txs.append(tx_s)
            comps.append(comp_s)
            hops.append(step + 1)

        if success:
            success_delays.append(total_delay)
            penalized_delays.append(total_delay)
        else:
            penalized_delays.append(penalty_delay)

    return {
        "algorithm": variant.name,
        "variant": variant.name,
        "label": variant.label,
        "high_compute": float(cmax),
        "episodes": int(episodes),
        "deadline_s": deadline,
        "success_rate": float(np.mean(success_flags)) if success_flags else 0.0,
        "reach_rate": float(np.mean(reached_flags)) if reached_flags else 0.0,
        "avg_success_delay": float(np.mean(success_delays)) if success_delays else np.nan,
        "avg_reached_delay": float(np.mean(reached_delays)) if reached_delays else np.nan,
        "avg_penalized_delay": float(np.mean(penalized_delays)) if penalized_delays else np.nan,
        "avg_prop": float(np.mean(props)) if props else np.nan,
        "avg_tx": float(np.mean(txs)) if txs else np.nan,
        "avg_comp": float(np.mean(comps)) if comps else np.nan,
        "avg_hops": float(np.mean(hops)) if hops else np.nan,
        "compute_rate": 0.0 if not variant.use_compute_action else float(np.mean(compute_flags)),
        "use_khop": int(variant.use_khop),
        "use_unified_reward": int(variant.use_unified_reward),
        "use_action_mask": int(variant.use_action_mask),
        "use_compute_action": int(variant.use_compute_action),
        "use_compute_aware_replay": int(variant.use_compute_aware_replay),
        "note": variant.note,
    }


# =========================
# 5. 固定 Cmax 模块消融
# =========================

def run_fixed_cmax_ablation():
    out_dir = OUT_DIR / f"fixed_Cmax_{int(DEFAULT_CMAX)}"
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_rows = []

    for variant in PAPER_VARIANTS:
        for seed in SEEDS:
            print("\n" + "=" * 100)
            print(f"Fixed-Cmax ablation | variant={variant.name} | Cmax={DEFAULT_CMAX} | seed={seed}")
            print("=" * 100)

            set_two_tier_compute_config(DEFAULT_CMAX)
            set_global_seed(seed)
            set_all_global_seed(seed)

            agent, hist = train_one_variant(
                variant=variant,
                high_compute=DEFAULT_CMAX,
                grid_size=GRID_SIZE,
                episodes=TRAIN_EPISODES,
                seed=seed,
                max_steps=MAX_STEPS,
                print_every=100,
            )

            metrics = evaluate_variant_penalized(
                agent=agent,
                variant=variant,
                cmax=DEFAULT_CMAX,
                grid_size=GRID_SIZE,
                episodes=EVAL_EPISODES,
                eval_seed=10000 + int(seed),
                max_steps=MAX_STEPS,
            )
            metrics["run_seed"] = int(seed)
            metrics["train_episodes"] = int(TRAIN_EPISODES)
            raw_rows.append(metrics)

            np.savez(
                out_dir / f"history_{variant.name.replace('/', '_')}_seed{seed}.npz",
                returns=np.asarray(hist["returns"], dtype=float),
                steps=np.asarray(hist["steps"], dtype=float),
                losses=np.asarray(hist["losses"], dtype=float),
                episode_success=np.asarray(hist["episode_success"], dtype=float),
            )

    raw_df = pd.DataFrame(raw_rows)
    summary_df = summarize_with_ci(raw_df, group_cols=["variant"])

    raw_df.to_csv(out_dir / "ctddqn_ablation_v2_fixed_raw.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(out_dir / "ctddqn_ablation_v2_fixed_summary.csv", index=False, encoding="utf-8-sig")

    plot_fixed_ablation(summary_df, out_dir)
    return raw_df, summary_df


def plot_fixed_ablation(summary_df: pd.DataFrame, out_dir: Path):
    # 1) penalized delay 柱状图
    df = summary_df.copy()
    order = ["Full-CTDDQN", "w/o-Khop", "w/o-ComputeAction", "w/o-ComputeReplay"]
    df["order"] = df["variant"].map({v: i for i, v in enumerate(order)})
    df = df.sort_values("order")

    labels = df["label"].tolist()
    x = np.arange(len(labels))

    plt.figure(figsize=(8.0, 5.2), dpi=300)
    plt.bar(x, df["avg_penalized_delay_mean"], yerr=df["avg_penalized_delay_ci"], capsize=5)
    plt.xticks(x, labels, rotation=15)
    plt.ylabel("惩罚后平均端到端时延 / s")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "ablation_penalized_delay_bar.png", dpi=300)
    plt.close()

    # 2) success rate 柱状图
    plt.figure(figsize=(8.0, 5.2), dpi=300)
    plt.bar(x, df["success_rate_mean"], yerr=df["success_rate_ci"], capsize=5)
    plt.xticks(x, labels, rotation=15)
    plt.ylabel("任务成功率")
    plt.ylim(0, 1.05)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "ablation_success_rate_bar.png", dpi=300)
    plt.close()


# =========================
# 6. 可选：Cmax 敏感性分析
# =========================

def run_compute_sensitivity():
    out_dir = OUT_DIR / "compute_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)

    variants = [v for v in PAPER_VARIANTS if v.name in SENSITIVITY_VARIANT_NAMES]
    raw_rows = []

    for cmax in HIGH_COMPUTE_LEVELS:
        for variant in variants:
            for seed in SEEDS:
                print("\n" + "#" * 100)
                print(f"Compute sensitivity | variant={variant.name} | Cmax={cmax} | seed={seed}")
                print("#" * 100)

                set_two_tier_compute_config(cmax)
                set_global_seed(seed)
                set_all_global_seed(seed)

                agent, hist = train_one_variant(
                    variant=variant,
                    high_compute=cmax,
                    grid_size=GRID_SIZE,
                    episodes=TRAIN_EPISODES,
                    seed=seed,
                    max_steps=MAX_STEPS,
                    print_every=100,
                )

                metrics = evaluate_variant_penalized(
                    agent=agent,
                    variant=variant,
                    cmax=cmax,
                    grid_size=GRID_SIZE,
                    episodes=EVAL_EPISODES,
                    eval_seed=20000 + int(seed),
                    max_steps=MAX_STEPS,
                )
                metrics["run_seed"] = int(seed)
                metrics["train_episodes"] = int(TRAIN_EPISODES)
                raw_rows.append(metrics)

    raw_df = pd.DataFrame(raw_rows)
    summary_df = summarize_with_ci(raw_df, group_cols=["variant", "high_compute"])

    raw_df.to_csv(out_dir / "ctddqn_compute_sensitivity_v2_raw.csv", index=False, encoding="utf-8-sig")
    summary_df.to_csv(out_dir / "ctddqn_compute_sensitivity_v2_summary.csv", index=False, encoding="utf-8-sig")

    plot_compute_sensitivity(summary_df, out_dir)
    return raw_df, summary_df


def plot_compute_sensitivity(summary_df: pd.DataFrame, out_dir: Path):
    plt.figure(figsize=(8.2, 5.2), dpi=300)

    markers = {
        "Full-CTDDQN": "o",
        "w/o-Khop": "s",
        "w/o-ComputeAction": "^",
    }

    for variant, g in summary_df.groupby("variant"):
        g = g.sort_values("high_compute")
        label = str(g["label"].iloc[0])
        plt.errorbar(
            g["high_compute"],
            g["avg_penalized_delay_mean"],
            yerr=g["avg_penalized_delay_ci"],
            marker=markers.get(variant, "o"),
            linewidth=1.6,
            markersize=4.5,
            capsize=3,
            label=label,
        )

    plt.xlabel(r"高算力卫星最大计算能力 $C_{\max}$")
    plt.ylabel("惩罚后平均端到端时延 / s")
    plt.grid(True, alpha=0.25)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(out_dir / "compute_sensitivity_penalized_delay.png", dpi=300)
    plt.close()


# =========================
# 7. 主函数
# =========================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    config = {
        "grid_size": GRID_SIZE,
        "train_episodes": TRAIN_EPISODES,
        "eval_episodes": EVAL_EPISODES,
        "max_steps": MAX_STEPS,
        "seeds": list(SEEDS),
        "default_cmax": DEFAULT_CMAX,
        "low_compute": LOW_COMPUTE,
        "high_compute_ratio": HIGH_COMPUTE_RATIO,
        "compute_jitter": COMPUTE_JITTER,
        "deadline_s": DEFAULT_FINAL_CFG.deadline_s,
        "paper_variants": [v.__dict__ for v in PAPER_VARIANTS],
        "high_compute_levels_for_sensitivity": list(HIGH_COMPUTE_LEVELS),
    }
    (OUT_DIR / "ctddqn_ablation_v2_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    fixed_raw, fixed_summary = run_fixed_cmax_ablation()

    # 默认不自动跑敏感性实验，避免计算量过大。
    # 如果需要画 Cmax 曲线，把下一行取消注释。
    # sens_raw, sens_summary = run_compute_sensitivity()

    print("\n固定 Cmax 模块消融结果：")
    print(fixed_summary[[
        "variant",
        "success_rate_mean",
        "avg_success_delay_mean",
        "avg_penalized_delay_mean",
        "compute_rate_mean",
        "avg_comp_mean",
    ]])


if __name__ == "__main__":
    main()
