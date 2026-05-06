"""
CTDDQN 模块级消融实验脚本。

用于回应审稿意见：
- 去除 K-hop 前瞻；
- 去除统一回报机制；
- 去除合法动作约束；
- 去除并行动作/计算动作；
- Full CTDDQN 完整模型。

运行：
    python run_ctddqn_ablation.py

输出：
    ctddqn_ablation_results/ctddqn_ablation_raw.csv
    ctddqn_ablation_results/ctddqn_ablation_summary.csv

说明：
1. 默认使用单随机种子 seed=0，便于快速得到论文补充实验。
2. 若要更严谨，可将 SEEDS 改成 (0, 1, 2, 3, 4)。
3. 本脚本默认复用你当前 final dynamic 环境设置：
   dynamic_env_utils_final.py
   dynamic_eval_utils_final.py
   fair_baseline_common.py
   sunshi_last_multiseed_revision.py
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from pathlib import Path
import json
import random
from types import MethodType

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from sunshi_last_multiseed_revision import FixedQNet, set_global_seed
from fair_baseline_common import sample_pair, _valid_actions
from dynamic_env_utils_final import (
    build_dynamic_env,
    reset_episode_internal_flags,
    DEFAULT_FINAL_CFG,
    patch_global_task_params,
    set_all_global_seed,
)
from dynamic_eval_utils_final import evaluate_agent_deadline


# =========================
# 1. 全局实验配置
# =========================

GRID_SIZE = 15
TRAIN_EPISODES = 3000        # 正式论文可改为 5000
EVAL_EPISODES = 100
MAX_STEPS = 120
SEEDS = (0,)                 # 正式论文可改为 (0, 1, 2, 3, 4)
OUT_DIR = Path("ctddqn_ablation_results")


def safe_name(name: str) -> str:
    """
    将消融项名称转换为安全文件名，避免 w/o-Khop 里的 / 被系统识别为目录分隔符。
    """
    return (
        str(name)
        .replace("/", "_")
        .replace("\\", "_")
        .replace(" ", "_")
        .replace(":", "_")
        .replace("*", "_")
        .replace("?", "_")
        .replace('"', "_")
        .replace("<", "_")
        .replace(">", "_")
        .replace("|", "_")
    )


@dataclass
class AblationVariant:
    name: str
    use_khop: bool = True
    use_unified_reward: bool = True
    use_action_mask: bool = True
    use_compute_action: bool = True
    use_compute_aware_replay: bool = True
    note: str = ""


VARIANTS = [
    AblationVariant(
        name="Full-CTDDQN",
        use_khop=True,
        use_unified_reward=True,
        use_action_mask=True,
        use_compute_action=True,
        use_compute_aware_replay=True,
        note="完整模型：K-hop前瞻+统一回报+合法动作约束+计算动作+计算样本强化",
    ),
    AblationVariant(
        name="w/o-Khop",
        use_khop=False,
        use_unified_reward=True,
        use_action_mask=True,
        use_compute_action=True,
        use_compute_aware_replay=True,
        note="去除K-hop前瞻，仅允许当前节点本地计算收益估计",
    ),
    AblationVariant(
        name="w/o-UnifiedReward",
        use_khop=True,
        use_unified_reward=False,
        use_action_mask=True,
        use_compute_action=True,
        use_compute_aware_replay=True,
        note="去除统一回报整形，仅使用环境原始奖励",
    ),
    AblationVariant(
        name="w/o-LegalMask",
        use_khop=True,
        use_unified_reward=True,
        use_action_mask=False,
        use_compute_action=True,
        use_compute_aware_replay=True,
        note="去除合法动作约束，动作空间始终为0~4",
    ),
    AblationVariant(
        name="w/o-ComputeAction",
        use_khop=True,
        use_unified_reward=True,
        use_action_mask=True,
        use_compute_action=False,
        use_compute_aware_replay=False,
        note="去除并行动作/计算动作，只保留路由动作0~3",
    ),
    AblationVariant(
        name="w/o-ComputeReplay",
        use_khop=True,
        use_unified_reward=True,
        use_action_mask=True,
        use_compute_action=True,
        use_compute_aware_replay=False,
        note="去除计算相关样本过采样，验证计算样本强化的贡献",
    ),
]


# =========================
# 2. Agent 定义
# =========================

class AblationCTDDQNAgent:
    """
    Double-DQN Agent，支持：
    - 合法动作掩码开关；
    - 计算样本过采样开关；
    - 计算动作移除开关。
    """

    def __init__(
        self,
        variant: AblationVariant,
        state_size=21,
        action_size=5,
        lr=5e-5,
        gamma=0.96,
        eps_start=1.0,
        eps_min=0.025,
        eps_decay=0.99955,
        batch_size=256,
        tau=0.001,
        replay_size=140000,
        comp_replay_size=50000,
        comp_oversample_ratio=0.70,
    ):
        self.variant = variant
        self.gamma = float(gamma)
        self.epsilon = float(eps_start)
        self.epsilon_min = float(eps_min)
        self.epsilon_decay = float(eps_decay)
        self.batch_size = int(batch_size)
        self.tau = float(tau)
        self.comp_oversample_ratio = float(comp_oversample_ratio)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[{variant.name}] Using device: {self.device}")

        self.q_network = FixedQNet(state_size, action_size).to(self.device)
        self.target_network = FixedQNet(state_size, action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = deque(maxlen=int(replay_size))
        self.memory_comp = deque(maxlen=int(comp_replay_size))
        self.action_size = int(action_size)

    def _sanitize_valid(self, valid):
        if not self.variant.use_action_mask:
            valid = list(range(self.action_size))
        else:
            valid = list(valid) if valid else list(range(self.action_size))

        if not self.variant.use_compute_action:
            valid = [a for a in valid if int(a) != 4]

        if not valid:
            valid = [0]
        return [int(a) for a in valid]

    def act(self, state, training=True, valid=None):
        valid = self._sanitize_valid(valid)

        if training and random.random() < self.epsilon:
            return int(random.choice(valid))

        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)

        with torch.no_grad():
            q = self.q_network(s)[0]

        if self.variant.use_action_mask or (not self.variant.use_compute_action):
            q_masked = torch.full_like(q, -1e9)
            q_masked[valid] = q[valid]
            return int(torch.argmax(q_masked).item())

        return int(torch.argmax(q).item())

    def remember(self, state, action, reward, next_state, done, valid_next, comp_flag=False):
        valid_next = self._sanitize_valid(valid_next)
        item = (state, int(action), float(reward), next_state, bool(done), valid_next)
        self.memory.append(item)

        if self.variant.use_compute_aware_replay and comp_flag:
            # 计算动作在原始经验中较少，过采样用于验证“计算样本强化”的贡献。
            for _ in range(4):
                self.memory_comp.append(item)
            for _ in range(2):
                self.memory.append(item)

    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0.0

        k = 0
        if self.variant.use_compute_aware_replay:
            k = min(int(self.batch_size * self.comp_oversample_ratio), len(self.memory_comp))

        batch = []
        if k > 0:
            batch += random.sample(self.memory_comp, k)
        batch += random.sample(self.memory, self.batch_size - len(batch))

        states, actions, rewards, next_states, dones, valid_next = zip(*batch)

        states = torch.tensor(np.array(states), dtype=torch.float32, device=self.device)
        actions = torch.tensor(actions, dtype=torch.long, device=self.device)
        rewards = torch.tensor(rewards, dtype=torch.float32, device=self.device)
        next_states = torch.tensor(np.array(next_states), dtype=torch.float32, device=self.device)
        dones = torch.tensor(dones, dtype=torch.bool, device=self.device)

        q_sa = self.q_network(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q_online = self.q_network(next_states)
            q_target = self.target_network(next_states)

            q_online_masked = torch.full_like(q_online, -1e9)
            q_target_masked = torch.full_like(q_target, -1e9)

            for i, acts in enumerate(valid_next):
                if acts:
                    q_online_masked[i, acts] = q_online[i, acts]
                    q_target_masked[i, acts] = q_target[i, acts]

            next_actions = torch.argmax(q_online_masked, dim=1)
            next_q = q_target_masked.gather(1, next_actions.unsqueeze(1)).squeeze(1)

            target = rewards + self.gamma * next_q * (~dones)

        loss = nn.SmoothL1Loss()(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        with torch.no_grad():
            for tp, qp in zip(self.target_network.parameters(), self.q_network.parameters()):
                tp.copy_(self.tau * qp + (1.0 - self.tau) * tp)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return float(loss.item())


# =========================
# 3. K-hop 前瞻开关
# =========================

def _manhattan(env, a, b):
    ai, aj = env._get_grid_position(a)
    bi, bj = env._get_grid_position(b)
    return abs(ai - bi) + abs(aj - bj)


def _local_only_pick_best_compute_node(self, current, dest, data_factor, k_hop=0, topk=1):
    """
    w/o K-hop 前瞻时使用：
    只评估“当前节点本地计算”，不再搜索K跳邻域候选计算节点。
    """
    if current >= self.num_sats:
        return None, None, self.est_path_time(current, dest, data_factor)

    if getattr(self, "compute_capacity", None) is None:
        return None, None, self.est_path_time(current, dest, data_factor)

    if float(self.compute_capacity[current]) <= 0:
        return None, None, self.est_path_time(current, dest, data_factor)

    t_no = self.est_path_time(current, dest, data_factor)
    t_comp = (
        self.compute_time_here(current, data_factor)
        + self.est_path_time(current, dest, data_factor * self.compression_ratio)
    )

    return int(current), float(t_comp), float(t_no)


def _patch_env_for_variant(env, variant: AblationVariant):
    """
    根据消融设置修改环境行为。
    """
    if not variant.use_khop:
        env.pick_best_compute_node = MethodType(_local_only_pick_best_compute_node, env)

    return env


def _estimate_compute_gain(env, current_node, dest, data_factor, variant: AblationVariant):
    """
    估计计算动作收益，用于训练早期的弱动作先验。
    """
    if (not variant.use_compute_action) or data_factor <= 0.6 or current_node >= env.num_sats:
        return 0.0

    try:
        if variant.use_khop:
            best_node, best_time, t_no = env.pick_best_compute_node(
                current_node, dest, data_factor, k_hop=4, topk=12
            )
        else:
            best_node, best_time, t_no = _local_only_pick_best_compute_node(
                env, current_node, dest, data_factor
            )

        if best_node is None or best_time is None:
            return 0.0

        return float(t_no - best_time)
    except Exception:
        return 0.0


# =========================
# 4. 动作选择与奖励
# =========================

def _select_ablation_action(
    agent: AblationCTDDQNAgent,
    env,
    state,
    valid,
    current_node,
    dest,
    has_compute,
    data_factor,
    step_count=0,
    training=True,
    episode=0,
    total_episodes=1,
):
    variant = agent.variant

    if not variant.use_compute_action:
        valid = [a for a in valid if int(a) != 4]

    if not variant.use_action_mask:
        valid = list(range(5))
        if not variant.use_compute_action:
            valid = [0, 1, 2, 3]

    if not valid:
        valid = [0]

    gain = _estimate_compute_gain(env, current_node, dest, data_factor, variant)
    compute_valid = (
        variant.use_compute_action
        and (4 in valid)
        and (not has_compute)
        and data_factor > 0.6
    )

    # Full模型和相关消融中保留“并行动作设计”的训练期弱先验。
    if training and compute_valid and gain > 0.001:
        phase = min(1.0, float(episode) / max(1.0, float(total_episodes) * 0.70))
        p_compute = max(0.10, 0.42 * (1.0 - phase))
        if random.random() < p_compute:
            return 4

    action = agent.act(state, training=training, valid=valid)

    # 评估期若计算收益明确，则允许计算动作，体现K-hop前瞻的作用。
    if (not training) and compute_valid and gain > 0.003 and _manhattan(env, current_node, dest) >= 3:
        return 4

    return int(action)


def _shape_reward(
    env,
    old_node,
    new_node,
    dest,
    visited_before,
    raw_reward,
    comp_lat_step,
    link_lat_step,
    old_df,
    new_df,
    has_compute,
    step_count,
    variant: AblationVariant,
):
    """
    统一回报机制：
    - 进度奖励；
    - 链路时延惩罚；
    - 计算开销惩罚；
    - 压缩收益奖励；
    - 未计算轻惩罚；
    - 环路/原地惩罚；
    - 到达奖励。
    """
    if not variant.use_unified_reward:
        return float(raw_reward)

    reward = float(raw_reward)

    old_md = _manhattan(env, old_node, dest)
    new_md = _manhattan(env, new_node, dest)
    reward += 0.20 * (old_md - new_md)

    reward -= 0.55 * float(link_lat_step) / 5.0
    reward -= 0.10 * float(comp_lat_step) / 5.0

    if new_df < old_df:
        reward += 2.40
    elif variant.use_compute_action and (not has_compute) and old_df >= 0.99 and step_count >= 3:
        reward -= 0.35

    if new_node in visited_before:
        reward -= 0.90
    if new_node == old_node:
        reward -= 0.85

    if new_node == dest:
        reward += 8.0

    if step_count > 40:
        reward -= 0.22

    return float(np.clip(reward, -6.0, 7.0))


# =========================
# 5. 训练与评估
# =========================

def train_one_variant(
    variant: AblationVariant,
    grid_size=GRID_SIZE,
    episodes=TRAIN_EPISODES,
    seed=0,
    max_steps=MAX_STEPS,
    print_every=100,
):
    patch_global_task_params(DEFAULT_FINAL_CFG)
    set_global_seed(seed)
    set_all_global_seed(seed)

    agent = AblationCTDDQNAgent(variant=variant)
    rng = random.Random(seed)

    ep_returns, ep_steps, ep_losses, ep_success = [], [], [], []

    for ep in range(int(episodes)):
        env = build_dynamic_env(
            grid_size=grid_size,
            seed=seed,
            episode_idx=ep // max(1, DEFAULT_FINAL_CFG.dynamic_update_interval),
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
            # 不允许计算时，保持 data_factor=1.0，动作空间去除4。
            has_compute = True

        state = env.get_state(cur, dest, visited, 0, has_compute=has_compute, data_factor=data_factor)

        total_reward, total_loss, n_updates = 0.0, 0.0, 0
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
                training=True,
                episode=ep,
                total_episodes=episodes,
            )

            old_node = cur
            old_df = data_factor
            old_visited = set(visited)

            next_state, reward, done, cur, visited, has_compute_ret, compute_node_ret, comp_lat_step, link_lat_step, data_factor_ret = env.step(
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
                # 强制纯路由，不允许压缩状态污染。
                has_compute = True
                compute_node = None
                data_factor = 1.0

            shaped = _shape_reward(
                env,
                old_node,
                cur,
                dest,
                old_visited,
                reward,
                comp_lat_step,
                link_lat_step,
                old_df,
                data_factor,
                has_compute,
                step,
                variant,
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

            agent.remember(state, action, shaped, next_state, done, valid_next, comp_flag=comp_flag)

            state = next_state
            total_reward += shaped

            if len(agent.memory) >= agent.batch_size:
                total_loss += agent.replay()
                n_updates += 1

            if done:
                reached = (cur == dest)
                break

        ep_returns.append(total_reward)
        ep_steps.append(step + 1)
        ep_losses.append(total_loss / n_updates if n_updates > 0 else float("nan"))
        ep_success.append(1 if reached else 0)

        if (ep + 1) % int(print_every) == 0 or ep == 0:
            print(
                f"[{variant.name}][seed={seed}] "
                f"ep={ep + 1}/{episodes} "
                f"return={np.mean(ep_returns[-print_every:]):.3f} "
                f"succ100={np.mean(ep_success[-100:]):.3f} "
                f"eps={agent.epsilon:.4f}"
            )

    hist = {
        "returns": ep_returns,
        "steps": ep_steps,
        "losses": ep_losses,
        "episode_success": ep_success,
    }

    return agent, hist


def eval_one_variant(
    agent: AblationCTDDQNAgent,
    variant: AblationVariant,
    grid_size=GRID_SIZE,
    episodes=EVAL_EPISODES,
    eval_seed=2026,
    max_steps=MAX_STEPS,
):
    def action_fn(agent, env, state, valid, current_node, dest, has_compute, data_factor):
        env = _patch_env_for_variant(env, variant)

        if variant.use_action_mask:
            prev2 = getattr(env, "_prev2_node", None)
            valid_use = _valid_actions(env, current_node, has_compute, data_factor, prev2=prev2)
        else:
            valid_use = list(range(5))

        if not variant.use_compute_action:
            valid_use = [a for a in valid_use if int(a) != 4]
            if not valid_use:
                valid_use = [0]

        return _select_ablation_action(
            agent,
            env,
            state,
            valid_use,
            current_node,
            dest,
            has_compute,
            data_factor,
            step_count=0,
            training=False,
        )

    metrics = evaluate_agent_deadline(
        agent,
        action_fn,
        grid_size=grid_size,
        episodes=episodes,
        eval_seed=eval_seed,
        max_steps=max_steps,
        deadline=DEFAULT_FINAL_CFG.deadline_s,
        name=variant.name,
    )

    metrics["variant"] = variant.name
    metrics["use_khop"] = int(variant.use_khop)
    metrics["use_unified_reward"] = int(variant.use_unified_reward)
    metrics["use_action_mask"] = int(variant.use_action_mask)
    metrics["use_compute_action"] = int(variant.use_compute_action)
    metrics["use_compute_aware_replay"] = int(variant.use_compute_aware_replay)
    metrics["note"] = variant.note

    if not variant.use_compute_action:
        metrics["compute_rate"] = 0.0

    return metrics


# =========================
# 6. 汇总
# =========================

def summarize_ablation(raw_df: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "success_rate",
        "reach_rate",
        "avg_total",
        "avg_prop",
        "avg_tx",
        "avg_comp",
        "avg_hops",
        "compute_rate",
        "main_delay",
        "main_success_rate",
    ]

    rows = []
    for variant, g in raw_df.groupby("variant"):
        row = {"variant": variant}
        row["n_seeds"] = int(g["seed"].nunique())

        for col in numeric_cols:
            vals = pd.to_numeric(g[col], errors="coerce").dropna().to_numpy(dtype=float)
            if vals.size == 0:
                row[f"{col}_mean"] = np.nan
                row[f"{col}_std"] = np.nan
            else:
                row[f"{col}_mean"] = float(np.mean(vals))
                row[f"{col}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0

        # 记录模块开关
        first = g.iloc[0]
        row["use_khop"] = int(first["use_khop"])
        row["use_unified_reward"] = int(first["use_unified_reward"])
        row["use_action_mask"] = int(first["use_action_mask"])
        row["use_compute_action"] = int(first["use_compute_action"])
        row["use_compute_aware_replay"] = int(first["use_compute_aware_replay"])
        row["note"] = first["note"]

        rows.append(row)

    out = pd.DataFrame(rows)

    # 以Full为基准，计算性能下降量
    full = out[out["variant"] == "Full-CTDDQN"]
    if not full.empty:
        base_delay = float(full.iloc[0]["avg_total_mean"])
        base_success = float(full.iloc[0]["success_rate_mean"])

        out["delay_increase_vs_full"] = out["avg_total_mean"] - base_delay
        out["success_drop_vs_full"] = base_success - out["success_rate_mean"]

    return out.sort_values("avg_total_mean").reset_index(drop=True)


def run_ablation():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    DEFAULT_FINAL_CFG.grid_size = GRID_SIZE
    patch_global_task_params(DEFAULT_FINAL_CFG)

    (OUT_DIR / "ablation_config.json").write_text(
        json.dumps(
            {
                "grid_size": GRID_SIZE,
                "train_episodes": TRAIN_EPISODES,
                "eval_episodes": EVAL_EPISODES,
                "max_steps": MAX_STEPS,
                "seeds": list(SEEDS),
                "deadline_s": DEFAULT_FINAL_CFG.deadline_s,
                "variants": [v.__dict__ for v in VARIANTS],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    raw_rows = []

    for variant in VARIANTS:
        for seed in SEEDS:
            print("\n" + "#" * 100)
            print(f"Running ablation variant={variant.name}, seed={seed}")
            print("#" * 100)

            set_global_seed(seed)
            set_all_global_seed(seed)

            agent, hist = train_one_variant(
                variant=variant,
                grid_size=GRID_SIZE,
                episodes=TRAIN_EPISODES,
                seed=seed,
                max_steps=MAX_STEPS,
                print_every=100,
            )

            metrics = eval_one_variant(
                agent=agent,
                variant=variant,
                grid_size=GRID_SIZE,
                episodes=EVAL_EPISODES,
                eval_seed=10000 + int(seed),
                max_steps=MAX_STEPS,
            )

            metrics["seed"] = int(seed)
            metrics["train_episodes"] = int(TRAIN_EPISODES)
            metrics["grid_size"] = int(GRID_SIZE)
            raw_rows.append(metrics)

            # 保存每个消融项训练历史，后面可画收敛曲线
            hist_path = OUT_DIR / f"history_{safe_name(variant.name)}_seed{seed}.npz"
            np.savez(
                hist_path,
                returns=np.asarray(hist["returns"], dtype=float),
                steps=np.asarray(hist["steps"], dtype=float),
                losses=np.asarray(hist["losses"], dtype=float),
                episode_success=np.asarray(hist["episode_success"], dtype=float),
            )

    raw_df = pd.DataFrame(raw_rows)
    raw_csv = OUT_DIR / "ctddqn_ablation_raw.csv"
    raw_df.to_csv(raw_csv, index=False, encoding="utf-8-sig")

    summary_df = summarize_ablation(raw_df)
    summary_csv = OUT_DIR / "ctddqn_ablation_summary.csv"
    summary_df.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    try:
        raw_df.to_excel(OUT_DIR / "ctddqn_ablation_raw.xlsx", index=False)
        summary_df.to_excel(OUT_DIR / "ctddqn_ablation_summary.xlsx", index=False)
    except Exception as e:
        print(f"Excel保存失败，可忽略，CSV已保存。原因：{e}")

    print("\nAblation raw results:")
    print(raw_df[[
        "variant", "seed", "success_rate", "reach_rate",
        "avg_total", "avg_tx", "avg_comp", "avg_hops", "compute_rate"
    ]])

    print("\nAblation summary:")
    print(summary_df[[
        "variant",
        "success_rate_mean",
        "avg_total_mean",
        "compute_rate_mean",
        "delay_increase_vs_full",
        "success_drop_vs_full",
    ]])

    print(f"\n原始结果已保存：{raw_csv}")
    print(f"汇总结果已保存：{summary_csv}")

    return raw_df, summary_df


if __name__ == "__main__":
    run_ablation()
