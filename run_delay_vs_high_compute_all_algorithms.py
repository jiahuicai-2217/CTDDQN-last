# -*- coding: utf-8 -*-
"""
run_delay_vs_high_compute_all_algorithms_v2.py

功能：
    绘制“不同算法在不同高算力卫星最大计算能力 C_max 下的平均端到端时延曲线”。

本版本相较上一版的修改：
    1. 不再额外写 Route-only / Dijkstra 基线；
    2. 直接调用你提供的 DDQN_RoutingOnly_final.py：
        train_ddqn_route_only_final()
        eval_ddqn_route_only_final()
    3. 使用“算法注册表 ALGORITHM_REGISTRY”的形式组织不同算法，
       后续换成其他算法代码文件时，只需要改注册表，不需要改主流程。
    4. 支持三类算法入口：
        - train_eval：训练和评估封装在同一个函数中，如 CTDDQN；
        - train_then_eval：先 train，再 eval，如 DDQN-RouteOnly、DQN-CT、QL-CT、PPO；
        - eval_only：无需训练，只做评估，如 GA-CT。

放置位置：
    将本文件放到你的项目代码同一目录下运行。

依赖文件：
    sunshi_last_multiseed_revision.py
    fair_baseline_common.py
    dynamic_env_utils_final.py
    dynamic_eval_utils_final.py
    DDQN_RoutingOnly_final.py
    CTDDQN_dynamic_final.py
    DQN_CT_dynamic_final.py
    QL_CT_dynamic_final.py
    PPO_dynamic_final.py
    GA_CT_dynamic_final.py
    GA_CT_fair.py

运行方式：
    python run_delay_vs_high_compute_all_algorithms_v2.py

建议：
    - 快速调试：TRAIN_EPISODES=300, EVAL_EPISODES=30, SEEDS=[0]
    - 正式出图：TRAIN_EPISODES=5000, EVAL_EPISODES=100, SEEDS=[0]
    - 多随机种子：SEEDS=[0,1,2,3,4]，图中会自动带95%CI误差棒
"""

from __future__ import annotations

import copy
import importlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

try:
    from scipy import stats
except Exception:
    stats = None

from dynamic_env_utils_final import (
    DEFAULT_FINAL_CFG,
    patch_global_task_params,
    set_all_global_seed,
)


# ============================================================
# 1. 实验参数
# ============================================================

# 横坐标：高算力卫星最大计算能力 C_max
HIGH_COMPUTE_VALUES = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500]

# 快速生成代表性曲线用 [0]；正式多随机种子可改为 [0, 1, 2, 3, 4]
SEEDS = [0]

GRID_SIZE = 15

# 正式论文建议 3000~5000；调试时可先改成 300
TRAIN_EPISODES = 3000

# 每个 C_max 下评估任务数
EVAL_EPISODES = 100

MAX_STEPS = 120
PRINT_EVERY = 100

# GA 参数
GA_POP_SIZE = 12
GA_GENERATIONS = 10
GA_STALE_PLANNING = True
GA_PLANNING_LAG = 5
GA_PLANNING_OVERHEAD = 0.14

OUT_DIR = Path("delay_vs_high_compute_results_v2")

# 中文字体
matplotlib.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "Arial Unicode MS", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False


# ============================================================
# 2. 算法注册表
# ============================================================

@dataclass
class AlgorithmSpec:
    """
    算法配置说明。

    mode:
        train_eval:
            训练和评估由一个函数完成，例如：
                metrics, agent, history = train_eval_ctddqn_final(...)
        train_then_eval:
            先训练，再评估，例如：
                agent, history = train_xxx(...)
                metrics = eval_xxx(agent, ...)
        eval_only:
            无需训练，直接评估，例如 GA-CT。
    """
    name: str
    module: str
    mode: str

    train_func: Optional[str] = None
    eval_func: Optional[str] = None
    train_eval_func: Optional[str] = None

    enabled: bool = True
    plot_label: Optional[str] = None
    marker: str = "o"

    # 不同算法可能有专属额外参数
    train_extra_kwargs: Dict[str, Any] = field(default_factory=dict)
    eval_extra_kwargs: Dict[str, Any] = field(default_factory=dict)
    train_eval_extra_kwargs: Dict[str, Any] = field(default_factory=dict)


ALGORITHM_REGISTRY: List[AlgorithmSpec] = [
    AlgorithmSpec(
        name="DDQN-RouteOnly",
        module="DDQN_RoutingOnly_final",
        mode="train_then_eval",
        train_func="train_ddqn_route_only_final",
        eval_func="eval_ddqn_route_only_final",
        plot_label="DDQN-route",
        marker="^",
    ),
    AlgorithmSpec(
        name="GA-CT",
        module="GA_CT_dynamic_final",
        mode="eval_only",
        eval_func="eval_ga_ct_dynamic_final",
        plot_label="GA-CT",
        marker="x",
        eval_extra_kwargs={
            "pop_size": GA_POP_SIZE,
            "generations": GA_GENERATIONS,
            "stale_planning": GA_STALE_PLANNING,
            "planning_lag": GA_PLANNING_LAG,
            "planning_overhead": GA_PLANNING_OVERHEAD,
        },
    ),
    AlgorithmSpec(
        name="PPO",
        module="PPO_dynamic_final",
        mode="train_then_eval",
        train_func="train_ppo_final",
        eval_func="eval_ppo_final",
        plot_label="PPO",
        marker="*",
    ),
    AlgorithmSpec(
        name="QL-CT",
        module="QL_CT_dynamic_final",
        mode="train_then_eval",
        train_func="train_ql_ct_final",
        eval_func="eval_ql_ct_final",
        plot_label="QL-CT",
        marker="s",
    ),
    AlgorithmSpec(
        name="DQN-CT",
        module="DQN_CT_dynamic_final",
        mode="train_then_eval",
        train_func="train_dqn_ct_final",
        eval_func="eval_dqn_ct_final",
        plot_label="DQN-CT",
        marker="D",
    ),
    AlgorithmSpec(
        name="CTDDQN",
        module="CTDDQN_dynamic_final",
        mode="train_eval",
        train_eval_func="train_eval_ctddqn_final",
        plot_label="CTDDQN",
        marker="o",
    ),
]


# ============================================================
# 3. 通用工具函数
# ============================================================

def set_high_compute_value(cmax: float) -> None:
    DEFAULT_FINAL_CFG.low_compute = 50.0
    DEFAULT_FINAL_CFG.high_compute = float(cmax)
    DEFAULT_FINAL_CFG.high_compute_ratio = 0.25
    DEFAULT_FINAL_CFG.compute_jitter = 0.08
    patch_global_task_params(DEFAULT_FINAL_CFG)


def import_func(module_name: str, func_name: str) -> Callable:
    """
    动态导入函数。这样后续更换算法文件时，只需改注册表中的 module / func_name。
    """
    module = importlib.import_module(module_name)
    if not hasattr(module, func_name):
        raise AttributeError(f"模块 {module_name} 中没有函数 {func_name}")
    return getattr(module, func_name)


def safe_float(value: Any, default: float = np.nan) -> float:
    try:
        v = float(value)
        return v if np.isfinite(v) else default
    except Exception:
        return default


def normalize_metrics(spec: AlgorithmSpec, cmax: float, seed: int, metrics: Dict[str, Any]) -> Dict[str, Any]:
    """
    统一不同算法返回字段，方便汇总画图。
    """
    avg_total = metrics.get("avg_total", metrics.get("main_delay", metrics.get("eval_avg_delay_success", np.nan)))
    success_rate = metrics.get("success_rate", metrics.get("main_success_rate", metrics.get("eval_success_rate", np.nan)))

    return {
        "algorithm": spec.name,
        "plot_label": spec.plot_label or spec.name,
        "C_max": float(cmax),
        "seed": int(seed),
        "episodes": int(metrics.get("episodes", EVAL_EPISODES)),
        "avg_total": safe_float(avg_total),
        "success_rate": safe_float(success_rate),
        "reach_rate": safe_float(metrics.get("reach_rate")),
        "avg_prop": safe_float(metrics.get("avg_prop")),
        "avg_tx": safe_float(metrics.get("avg_tx")),
        "avg_comp": safe_float(metrics.get("avg_comp")),
        "avg_hops": safe_float(metrics.get("avg_hops")),
        "compute_rate": safe_float(metrics.get("compute_rate")),
        "deadline_s": safe_float(metrics.get("deadline_s", DEFAULT_FINAL_CFG.deadline_s)),
        "convergence_episode": safe_float(metrics.get("convergence_episode")),
        "final_return_mean_last100": safe_float(metrics.get("final_return_mean_last100")),
    }


def mean_std_ci(values, confidence: float = 0.95) -> Dict[str, float]:
    """
    计算均值、标准差和95%置信区间。
    单seed时 ci_half_width=0，多seed时自动显示误差棒。
    """
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)

    if n == 0:
        return {
            "n": 0,
            "mean": np.nan,
            "std": np.nan,
            "ci_half_width": np.nan,
            "ci_low": np.nan,
            "ci_high": np.nan,
        }

    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    if n > 1:
        if stats is not None:
            t_value = float(stats.t.ppf((1.0 + confidence) / 2.0, df=n - 1))
        else:
            t_value = 1.96
        half = float(t_value * std / math.sqrt(n))
    else:
        half = 0.0

    return {
        "n": n,
        "mean": mean,
        "std": std,
        "ci_half_width": half,
        "ci_low": mean - half,
        "ci_high": mean + half,
    }


# ============================================================
# 4. 统一算法运行器
# ============================================================

def run_algorithm_for_cmax_seed(spec: AlgorithmSpec, cmax: float, seed: int) -> Optional[Dict[str, Any]]:
    """
    在给定 C_max 与 seed 下运行一个算法。
    """
    if not spec.enabled:
        return None

    print("\n" + "-" * 90)
    print(f"算法：{spec.name} | C_max={cmax} | seed={seed}")
    print("-" * 90)

    try:
        if spec.mode == "train_eval":
            if not spec.train_eval_func:
                raise ValueError(f"{spec.name} 缺少 train_eval_func")

            train_eval_fn = import_func(spec.module, spec.train_eval_func)
            metrics, agent, history = train_eval_fn(
                grid_size=GRID_SIZE,
                episodes=TRAIN_EPISODES,
                eval_episodes=EVAL_EPISODES,
                seed=seed,
                out_dir=str(OUT_DIR / f"Cmax_{int(cmax)}" / f"seed_{seed}" / spec.name),
                max_steps=MAX_STEPS,
                print_every=PRINT_EVERY,
                **spec.train_eval_extra_kwargs,
            )
            return normalize_metrics(spec, cmax, seed, metrics)

        elif spec.mode == "train_then_eval":
            if not spec.train_func or not spec.eval_func:
                raise ValueError(f"{spec.name} 缺少 train_func 或 eval_func")

            train_fn = import_func(spec.module, spec.train_func)
            eval_fn = import_func(spec.module, spec.eval_func)

            agent, history = train_fn(
                grid_size=GRID_SIZE,
                episodes=TRAIN_EPISODES,
                max_steps=MAX_STEPS,
                seed=seed,
                print_every=PRINT_EVERY,
                **spec.train_extra_kwargs,
            )

            metrics = eval_fn(
                agent,
                grid_size=GRID_SIZE,
                episodes=EVAL_EPISODES,
                eval_seed=2026 + int(seed),
                deadline=DEFAULT_FINAL_CFG.deadline_s,
                max_steps=MAX_STEPS,
                **spec.eval_extra_kwargs,
            )
            return normalize_metrics(spec, cmax, seed, metrics)

        elif spec.mode == "eval_only":
            if not spec.eval_func:
                raise ValueError(f"{spec.name} 缺少 eval_func")

            eval_fn = import_func(spec.module, spec.eval_func)
            metrics = eval_fn(
                grid_size=GRID_SIZE,
                episodes=EVAL_EPISODES,
                eval_seed=2026 + int(seed),
                deadline=DEFAULT_FINAL_CFG.deadline_s,
                **spec.eval_extra_kwargs,
            )
            return normalize_metrics(spec, cmax, seed, metrics)

        else:
            raise ValueError(f"未知 mode：{spec.mode}")

    except Exception as e:
        print(f"[警告] {spec.name} 在 C_max={cmax}, seed={seed} 下运行失败：{e}")
        return {
            "algorithm": spec.name,
            "plot_label": spec.plot_label or spec.name,
            "C_max": float(cmax),
            "seed": int(seed),
            "episodes": EVAL_EPISODES,
            "avg_total": np.nan,
            "success_rate": np.nan,
            "reach_rate": np.nan,
            "avg_prop": np.nan,
            "avg_tx": np.nan,
            "avg_comp": np.nan,
            "avg_hops": np.nan,
            "compute_rate": np.nan,
            "deadline_s": float(DEFAULT_FINAL_CFG.deadline_s),
            "convergence_episode": np.nan,
            "final_return_mean_last100": np.nan,
            "error": str(e),
        }


def run_one_cmax_seed(cmax: float, seed: int) -> List[Dict[str, Any]]:
    """
    在一个 C_max 和一个 seed 下运行注册表中的所有算法。
    """
    set_high_compute_value(cmax)
    set_all_global_seed(seed)

    rows = []

    print("\n" + "=" * 100)
    print(f"开始实验：C_max={cmax}, seed={seed}")
    print("=" * 100)

    for spec in ALGORITHM_REGISTRY:
        row = run_algorithm_for_cmax_seed(spec, cmax, seed)
        if row is not None:
            rows.append(row)

    # 每个点保存一次
    point_dir = OUT_DIR / f"Cmax_{int(cmax)}" / f"seed_{seed}"
    point_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(point_dir / "metrics.csv", index=False, encoding="utf-8-sig")

    return rows


# ============================================================
# 5. 结果汇总与绘图
# ============================================================

def aggregate_results(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    对相同 algorithm 和 C_max 的多 seed 结果求均值、标准差和95%CI。
    """
    rows = []

    group_cols = ["algorithm", "plot_label", "C_max"]
    for (alg, label, cmax), g in raw_df.groupby(group_cols):
        delay_stats = mean_std_ci(g["avg_total"].values)
        success_stats = mean_std_ci(g["success_rate"].values)
        reach_stats = mean_std_ci(g["reach_rate"].values)
        compute_stats = mean_std_ci(g["compute_rate"].values)

        rows.append({
            "algorithm": alg,
            "plot_label": label,
            "C_max": float(cmax),
            "n_seed": int(delay_stats["n"]),
            "delay_mean": delay_stats["mean"],
            "delay_std": delay_stats["std"],
            "delay_ci_half": delay_stats["ci_half_width"],
            "delay_ci_low": delay_stats["ci_low"],
            "delay_ci_high": delay_stats["ci_high"],
            "success_mean": success_stats["mean"],
            "success_std": success_stats["std"],
            "success_ci_half": success_stats["ci_half_width"],
            "reach_mean": reach_stats["mean"],
            "compute_rate_mean": compute_stats["mean"],
            "compute_rate_std": compute_stats["std"],
        })

    return pd.DataFrame(rows).sort_values(["algorithm", "C_max"]).reset_index(drop=True)


def get_plot_order() -> List[str]:
    return [spec.name for spec in ALGORITHM_REGISTRY if spec.enabled]


def get_marker_map() -> Dict[str, str]:
    return {spec.name: spec.marker for spec in ALGORITHM_REGISTRY}


def plot_delay_vs_compute(summary_df: pd.DataFrame, out_png: Path) -> None:
    """
    绘制平均端到端时延 vs C_max。
    """
    alg_order = get_plot_order()
    marker_map = get_marker_map()

    plt.figure(figsize=(8.2, 5.8), dpi=500)

    for alg in alg_order:
        sub = summary_df[summary_df["algorithm"] == alg].sort_values("C_max")
        if sub.empty:
            continue

        label = str(sub["plot_label"].iloc[0])
        x = sub["C_max"].to_numpy(dtype=float)
        y = sub["delay_mean"].to_numpy(dtype=float)
        yerr = sub["delay_ci_half"].to_numpy(dtype=float)

        if np.isfinite(yerr).any() and np.nanmax(yerr) > 0:
            plt.errorbar(
                x,
                y,
                yerr=yerr,
                marker=marker_map.get(alg, "o"),
                linewidth=1.5,
                markersize=4,
                capsize=3,
                label=label,
            )
        else:
            plt.plot(
                x,
                y,
                marker=marker_map.get(alg, "o"),
                linewidth=1.5,
                markersize=4,
                label=label,
            )

    plt.xlabel(r"高算力卫星的最大计算能力 $C_{\max}$")
    plt.ylabel("平均端到端时延 / s")
    plt.grid(True, alpha=0.25, linestyle="--")
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png, dpi=500)
    plt.close()
    print(f"已保存图像：{out_png}")


def plot_success_vs_compute(summary_df: pd.DataFrame, out_png: Path) -> None:
    """
    可选：绘制服务成功率 vs C_max。
    """
    alg_order = get_plot_order()
    marker_map = get_marker_map()

    plt.figure(figsize=(8.2, 5.8), dpi=500)

    for alg in alg_order:
        sub = summary_df[summary_df["algorithm"] == alg].sort_values("C_max")
        if sub.empty:
            continue

        label = str(sub["plot_label"].iloc[0])
        plt.plot(
            sub["C_max"],
            sub["success_mean"],
            marker=marker_map.get(alg, "o"),
            linewidth=1.5,
            markersize=4,
            label=label,
        )

    plt.xlabel(r"高算力卫星的最大计算能力 $C_{\max}$")
    plt.ylabel("服务成功率")
    plt.ylim(-0.02, 1.02)
    plt.grid(True, alpha=0.25, linestyle="--")
    plt.legend(frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(out_png, dpi=500)
    plt.close()
    print(f"已保存图像：{out_png}")


# ============================================================
# 6. 主程序
# ============================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    exp_cfg = {
        "HIGH_COMPUTE_VALUES": HIGH_COMPUTE_VALUES,
        "SEEDS": SEEDS,
        "GRID_SIZE": GRID_SIZE,
        "TRAIN_EPISODES": TRAIN_EPISODES,
        "EVAL_EPISODES": EVAL_EPISODES,
        "MAX_STEPS": MAX_STEPS,
        "PRINT_EVERY": PRINT_EVERY,
        "DEFAULT_FINAL_CFG": copy.deepcopy(DEFAULT_FINAL_CFG).__dict__,
        "ALGORITHM_REGISTRY": [
            {
                "name": spec.name,
                "module": spec.module,
                "mode": spec.mode,
                "train_func": spec.train_func,
                "eval_func": spec.eval_func,
                "train_eval_func": spec.train_eval_func,
                "enabled": spec.enabled,
                "plot_label": spec.plot_label,
            }
            for spec in ALGORITHM_REGISTRY
        ],
    }

    (OUT_DIR / "experiment_config.json").write_text(
        json.dumps(exp_cfg, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    all_rows: List[Dict[str, Any]] = []

    for cmax in HIGH_COMPUTE_VALUES:
        for seed in SEEDS:
            rows = run_one_cmax_seed(cmax, seed)
            all_rows.extend(rows)

            # 中途保存，防止长时间训练中断后丢失结果
            pd.DataFrame(all_rows).to_csv(
                OUT_DIR / "raw_metrics_partial.csv",
                index=False,
                encoding="utf-8-sig",
            )

    raw_df = pd.DataFrame(all_rows)
    raw_csv = OUT_DIR / "delay_vs_high_compute_raw_metrics.csv"
    raw_df.to_csv(raw_csv, index=False, encoding="utf-8-sig")
    print(f"已保存原始结果：{raw_csv}")

    summary_df = aggregate_results(raw_df)
    summary_csv = OUT_DIR / "delay_vs_high_compute_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")
    print(f"已保存汇总结果：{summary_csv}")

    try:
        with pd.ExcelWriter(OUT_DIR / "delay_vs_high_compute_results.xlsx") as writer:
            raw_df.to_excel(writer, sheet_name="raw", index=False)
            summary_df.to_excel(writer, sheet_name="summary", index=False)
    except Exception as e:
        print(f"Excel保存失败，可忽略；CSV已保存。原因：{e}")

    plot_delay_vs_compute(summary_df, OUT_DIR / "delay_vs_high_compute.png")
    plot_success_vs_compute(summary_df, OUT_DIR / "success_vs_high_compute.png")

    print("\n" + "=" * 100)
    print("实验完成。主要输出文件：")
    print(f"1. 原始结果：{raw_csv}")
    print(f"2. 汇总结果：{summary_csv}")
    print(f"3. 时延图：{OUT_DIR / 'delay_vs_high_compute.png'}")
    print(f"4. 成功率图：{OUT_DIR / 'success_vs_high_compute.png'}")
    print("=" * 100)


if __name__ == "__main__":
    main()
