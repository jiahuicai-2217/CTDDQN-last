"""
Final dynamic LEO environment utilities for fair CT experiments.
- Medium dynamics: learnable but enough to weaken stale search.
- Applies the same data size / compression / heterogeneous compute to all algorithms.
Place this file in the same directory as your original project files.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import random
from typing import Any, Dict, Tuple

import numpy as np

import sunshi_last_multiseed_revision as smr
import fair_baseline_common as fbc

try:
    import sunshi_last_latency_optimized as ctopt
except Exception:  # CTDDQN optimized module may not be present in every folder
    ctopt = None


@dataclass
class FinalDynamicConfig:
    grid_size: int = 15
    seed: int = 0
    data_size_gb: float = 0.10
    compression_ratio: float = 0.20
    isl_rate_gbps: float = 5.0
    s2g_rate_gbps: float = 0.50
    s2g_ul_rate_gbps: float = 0.50
    deadline_s: float = 1.65
    low_compute: float = 10.0
    high_compute: float = 50.0
    high_compute_ratio: float = 0.25
    # Moderate dynamics. Do not make these too large, otherwise all algorithms collapse.
    # 动态扰动参数
    rate_jitter: float = 0.10
    congestion_prob: float = 0.10
    congestion_factor: float = 0.65
    link_drop_prob: float = 0.015
    compute_jitter: float = 0.08
    dynamic_update_interval: int = 2


DEFAULT_FINAL_CFG = FinalDynamicConfig()


def set_all_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        try:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        except Exception:
            pass
    except Exception:
        pass


def patch_global_task_params(cfg: FinalDynamicConfig = DEFAULT_FINAL_CFG) -> None:
    """Patch data size and compression ratio in the original modules."""
    smr.L_raw_Gb = float(cfg.data_size_gb)
    smr.compression_ratio = float(cfg.compression_ratio)
    smr.L_comp_Gb = float(cfg.data_size_gb) * float(cfg.compression_ratio)
    # Link-rate scale: keep ISL high and make S2G moderate so delay falls in 0.8~1.5s range.
    smr.ISL_Ravg = float(cfg.isl_rate_gbps)
    smr.S2G_Ravg = float(cfg.s2g_rate_gbps)
    smr.S2G_UL_Ravg = float(cfg.s2g_ul_rate_gbps)
    # fair_baseline_common may cache constants in some versions; patch if present.
    for name in ("L_raw_Gb", "compression_ratio", "L_comp_Gb", "ISL_Ravg", "S2G_Ravg", "S2G_UL_Ravg"):
        if hasattr(fbc, name):
            setattr(fbc, name, getattr(smr, name))
    if ctopt is not None:
        for name in ("L_raw_Gb", "compression_ratio", "L_comp_Gb", "ISL_Ravg", "S2G_Ravg", "S2G_UL_Ravg"):
            if hasattr(ctopt, name):
                setattr(ctopt, name, getattr(smr, name))


def _safe_recompute_env_stats(env: Any) -> None:
    if hasattr(env, "_compute_mean_link_costs"):
        env._compute_mean_link_costs()
    weights = []
    for (u, v), (dkm, rate) in getattr(env, "link_meta", {}).items():
        if dkm is None or rate in (None, 0):
            continue
        weights.append(float(dkm) / smr.c_km_s + float(smr.L_raw_Gb) / max(1e-6, float(rate)))
    env.delay_norm = float(np.median(weights)) if weights else 1.0
    if env.delay_norm <= 0:
        env.delay_norm = 1.0


def apply_final_static_config(env: Any, cfg: FinalDynamicConfig, seed: int | None = None) -> Any:
    """
    Apply two-tier heterogeneous compute, data size, and compression ratio.

    当前设定：
    - 高算力卫星占比 high_compute_ratio，默认 25%
    - 低算力卫星占比 1 - high_compute_ratio，默认 75%
    - 不再设置 mid_compute，避免出现第三档算力
    """
    patch_global_task_params(cfg)
    if seed is None:
        seed = cfg.seed

    rng = np.random.default_rng(seed)

    env.compression_ratio = float(cfg.compression_ratio)
    env.capacity_low = float(cfg.low_compute)
    env.capacity_high = float(cfg.high_compute)

    sat_n = int(env.num_sats)
    total_n = int(getattr(env, "total_nodes", env.num_sats))

    # 默认全部卫星为低算力
    cap = np.zeros(total_n, dtype=np.float32)
    cap[:sat_n] = float(cfg.low_compute)

    # 选取 25% 卫星作为高算力卫星
    high_n = max(1, int(round(sat_n * float(cfg.high_compute_ratio))))
    high_idx = rng.choice(np.arange(sat_n), size=high_n, replace=False)

    cap[high_idx] = float(cfg.high_compute)

    # 地面站计算能力保持为 0
    if total_n > sat_n:
        cap[sat_n:] = 0.0

    env.compute_capacity = cap

    # 记录索引，方便后续检查和论文统计
    env.high_compute_idx = set(map(int, high_idx.tolist()))
    env.low_compute_idx = set(int(i) for i in range(sat_n) if i not in env.high_compute_idx)

    _safe_recompute_env_stats(env)
    return env


def apply_medium_dynamics(env: Any, cfg: FinalDynamicConfig, episode_idx: int = 0, seed: int | None = None) -> Any:
    """Modify link rates and compute capacity for one dynamic snapshot."""
    if seed is None:
        seed = cfg.seed
    rng = np.random.default_rng(int(seed) + 7919 * int(episode_idx))

    if not hasattr(env, "_base_link_meta_final"):
        env._base_link_meta_final = copy.deepcopy(env.link_meta)
    if not hasattr(env, "_base_compute_capacity_final"):
        env._base_compute_capacity_final = np.array(env.compute_capacity, dtype=np.float32).copy()

    new_meta: Dict[Tuple[int, int], Tuple[float, float]] = {}
    for edge, (dkm, rate) in env._base_link_meta_final.items():
        if dkm is None or rate is None or rate <= 0:
            continue
        # very small transient drop: make edge almost unusable but keep topology connected in adjacency.
        if rng.random() < cfg.link_drop_prob:
            dyn_rate = max(1e-6, float(rate) * 0.08)
        else:
            jitter = float(rng.uniform(1.0 - cfg.rate_jitter, 1.0 + cfg.rate_jitter))
            cong = float(cfg.congestion_factor) if rng.random() < cfg.congestion_prob else 1.0
            dyn_rate = max(1e-6, float(rate) * jitter * cong)
        new_meta[edge] = (float(dkm), float(dyn_rate))
    env.link_meta = new_meta

    base_cap = np.array(env._base_compute_capacity_final, dtype=np.float32).copy()
    sat_n = int(env.num_sats)
    noise = rng.uniform(1.0 - cfg.compute_jitter, 1.0 + cfg.compute_jitter, size=sat_n).astype(np.float32)
    base_cap[:sat_n] *= noise
    base_cap[:sat_n] = np.maximum(base_cap[:sat_n], 1e-3)
    env.compute_capacity = base_cap
    _safe_recompute_env_stats(env)
    return env


def build_dynamic_env(grid_size: int = 15, seed: int = 0, episode_idx: int = 0,
                      cfg: FinalDynamicConfig = DEFAULT_FINAL_CFG):
    cfg = copy.copy(cfg)
    cfg.grid_size = int(grid_size)
    cfg.seed = int(seed)
    set_all_global_seed(seed)
    env = fbc.build_env(grid_size=grid_size)
    apply_final_static_config(env, cfg, seed=seed)
    apply_medium_dynamics(env, cfg, episode_idx=episode_idx, seed=seed)
    return env


class DynamicFixedGridSatelliteNetwork(smr.FixedGridSatelliteNetwork):
    """Drop-in replacement used by CTDDQN functions that instantiate the original env class."""
    def __init__(self, grid_size: int = 15, seed: int = 0, episode_idx: int = 0,
                 cfg: FinalDynamicConfig = DEFAULT_FINAL_CFG):
        super().__init__(grid_size=grid_size)
        self._final_cfg = copy.copy(cfg)
        self._final_seed = int(seed)
        self._final_episode_idx = int(episode_idx)
        apply_final_static_config(self, self._final_cfg, seed=seed)
        apply_medium_dynamics(self, self._final_cfg, episode_idx=episode_idx, seed=seed)

    def refresh_dynamic_snapshot(self, episode_idx: int) -> None:
        self._final_episode_idx = int(episode_idx)
        apply_medium_dynamics(self, self._final_cfg, episode_idx=episode_idx, seed=self._final_seed)


def patch_ctddqn_env_class(cfg: FinalDynamicConfig = DEFAULT_FINAL_CFG) -> None:
    """Patch CTDDQN module to use the same dynamic environment."""
    patch_global_task_params(cfg)
    smr.FixedGridSatelliteNetwork = DynamicFixedGridSatelliteNetwork
    if ctopt is not None and hasattr(ctopt, "FixedGridSatelliteNetwork"):
        ctopt.FixedGridSatelliteNetwork = DynamicFixedGridSatelliteNetwork


def reset_episode_internal_flags(env: Any) -> None:
    env._pending_compute_target = None
    env._pending_compute_saving = 0.0
    env._prev_node = None
    env._prev2_node = None
