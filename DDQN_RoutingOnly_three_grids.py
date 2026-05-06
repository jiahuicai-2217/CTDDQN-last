from __future__ import annotations
from collections import deque
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sunshi_last_multiseed_revision import FixedQNet, set_global_seed
from fair_baseline_common import sample_pair, _valid_actions
from dynamic_env_utils_final import build_dynamic_env, reset_episode_internal_flags, DEFAULT_FINAL_CFG
from dynamic_eval_utils_final import evaluate_agent_deadline


def _route_only_valid_actions(env, u, prev2=None):
    """
    只允许路由动作 0~3，禁用 compute 动作 4。
    """
    valid = _valid_actions(env, u, has_compute=True, data_factor=1.0, prev2=prev2)
    valid = [int(a) for a in valid if int(a) != 4]
    return valid if valid else [0]


class DDQNRouteOnlyAgent:
    """
    不带计算动作的 DDQN 路由基线。

    与 DQN-CT / CTDDQN 使用相同的 21 维状态输入和 Q 网络结构，
    但训练与评估时始终屏蔽 compute 动作，因此只学习路径选择。
    """
    def __init__(
        self,
        state_size=21,
        action_size=5,
        lr=5e-5,
        gamma=0.95,
        eps_start=1.0,
        eps_min=0.03,
        eps_decay=0.9996,
        batch_size=256,
        tau=0.001,
        replay_size=100000,
    ):
        self.gamma = float(gamma)
        self.epsilon = float(eps_start)
        self.epsilon_min = float(eps_min)
        self.epsilon_decay = float(eps_decay)
        self.batch_size = int(batch_size)
        self.tau = float(tau)
        self.action_size = int(action_size)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[DDQN-RouteOnly] Using device: {self.device}")

        self.q_network = FixedQNet(state_size, action_size).to(self.device)
        self.target_network = FixedQNet(state_size, action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())

        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = deque(maxlen=int(replay_size))

    def act(self, state, training=True, valid=None):
        valid = [int(a) for a in (valid or list(range(self.action_size))) if int(a) != 4]
        if not valid:
            valid = [0]

        if training and random.random() < self.epsilon:
            return int(random.choice(valid))

        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q = self.q_network(s)[0]

        q_masked = torch.full_like(q, -1e9)
        q_masked[valid] = q[valid]
        return int(torch.argmax(q_masked).item())

    def remember(self, state, action, reward, next_state, done, valid_next):
        valid_next = [int(a) for a in valid_next if int(a) != 4]
        if not valid_next:
            valid_next = [0]
        self.memory.append((state, int(action), float(reward), next_state, bool(done), valid_next))

    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0.0

        batch = random.sample(self.memory, self.batch_size)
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
            for i, acts in enumerate(valid_next):
                if acts:
                    q_online_masked[i, acts] = q_online[i, acts]

            next_actions = torch.argmax(q_online_masked, dim=1)
            next_q = q_target.gather(1, next_actions.unsqueeze(1)).squeeze(1)

            target = rewards + self.gamma * next_q * (~dones)

        loss = nn.SmoothL1Loss()(q_sa, target)

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        self.optimizer.step()

        with torch.no_grad():
            for target_param, q_param in zip(self.target_network.parameters(), self.q_network.parameters()):
                target_param.copy_(self.tau * q_param + (1.0 - self.tau) * target_param)

        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

        return float(loss.item())


def _shape_route_only_reward(env, old_node, new_node, dest, visited_before, raw_reward, link_lat_step):
    """
    路由基线奖励：
    - 鼓励朝目的节点前进；
    - 惩罚绕路、原地、重复访问；
    - 惩罚链路时延；
    - 不包含任何计算卸载收益。
    """
    reward = float(raw_reward)

    if new_node in visited_before:
        reward -= 1.0
    if new_node == old_node:
        reward -= 0.7

    reward -= 0.7 * float(link_lat_step) / 5.0

    old_i, old_j = env._get_grid_position(old_node)
    new_i, new_j = env._get_grid_position(new_node)
    dst_i, dst_j = env._get_grid_position(dest)

    old_dist = abs(old_i - dst_i) + abs(old_j - dst_j)
    new_dist = abs(new_i - dst_i) + abs(new_j - dst_j)

    reward += 0.25 * (old_dist - new_dist)

    if new_node == dest:
        reward += 5.0

    return float(np.clip(reward, -6.0, 6.0))


def train_ddqn_route_only_final(
    grid_size=15,
    episodes=5000,
    max_steps=120,
    seed=0,
    print_every=100,
):
    """
    训练不带计算动作的 DDQN 路由基线。
    """
    set_global_seed(seed)

    agent = DDQNRouteOnlyAgent()
    rng = random.Random(seed)

    ep_returns, ep_steps, ep_losses = [], [], []

    for ep in range(int(episodes)):
        env = build_dynamic_env(grid_size=grid_size, seed=seed, episode_idx=ep // 2)
        reset_episode_internal_flags(env)

        start, dest = sample_pair(env, rng)

        cur = start
        visited = {start}

        # 关键：始终不允许计算。
        # has_compute=True 只是为了屏蔽 valid_actions 中的 compute 动作。
        has_compute = True
        compute_node = None
        data_factor = 1.0

        state = env.get_state(cur, dest, visited, 0, has_compute=has_compute, data_factor=data_factor)

        total_reward = 0.0
        total_loss = 0.0
        n_updates = 0

        for step in range(int(max_steps)):
            prev2 = getattr(env, "_prev2_node", None)
            valid = _route_only_valid_actions(env, cur, prev2=prev2)

            action = agent.act(state, training=True, valid=valid)

            old_node = cur
            old_visited = set(visited)

            next_state, reward, done, cur, visited, _, _, _, link_lat_step, _ = env.step(
                cur,
                action,
                dest,
                visited,
                step,
                has_compute=True,
                compute_node=None,
                data_factor=1.0,
            )

            reward = _shape_route_only_reward(
                env,
                old_node,
                cur,
                dest,
                old_visited,
                reward,
                link_lat_step,
            )

            prev2_next = getattr(env, "_prev2_node", None)
            valid_next = _route_only_valid_actions(env, cur, prev2=prev2_next)

            agent.remember(state, action, reward, next_state, done, valid_next)

            state = next_state
            total_reward += reward

            if len(agent.memory) >= agent.batch_size:
                total_loss += agent.replay()
                n_updates += 1

            if done:
                break

        ep_returns.append(total_reward)
        ep_steps.append(step + 1)
        ep_losses.append(total_loss / n_updates if n_updates > 0 else float("nan"))

        if (ep + 1) % int(print_every) == 0 or ep == 0:
            print(
                f"[DDQN-RouteOnly][seed={seed}] "
                f"ep={ep + 1}/{episodes} "
                f"return={np.mean(ep_returns[-print_every:]):.3f} "
                f"eps={agent.epsilon:.4f}"
            )

    history = {
        "returns": ep_returns,
        "steps": ep_steps,
        "losses": ep_losses,
    }
    return agent, history


def eval_ddqn_route_only_final(
    agent,
    grid_size=15,
    episodes=100,
    eval_seed=2026,
    deadline=None,
    max_steps=120,
):
    """
    评估不带计算动作的 DDQN 路由基线。
    """
    def action_fn(agent, env, state, valid, current_node, dest, has_compute, data_factor):
        prev2 = getattr(env, "_prev2_node", None)
        valid_route = _route_only_valid_actions(env, current_node, prev2=prev2)
        return agent.act(state, training=False, valid=valid_route)

    metrics = evaluate_agent_deadline(
        agent,
        action_fn,
        grid_size=grid_size,
        episodes=episodes,
        eval_seed=eval_seed,
        max_steps=max_steps,
        deadline=deadline or DEFAULT_FINAL_CFG.deadline_s,
        name="DDQN-RouteOnly",
    )

    # 理论上不发生计算，显式置零，便于结果表对比。
    metrics["compute_rate"] = 0.0
    metrics["algorithm"] = "DDQN-RouteOnly"
    return metrics

def _normalize_route_only_row(grid_size, metrics):
    """
    将评估结果整理成和其他算法 summary.csv 类似的字段格式。
    """
    row = dict(metrics)
    row["grid_size"] = int(grid_size)
    row["algorithm"] = "DDQN-RouteOnly"
    row["episodes"] = float(row.get("episodes", 100))
    row["success_rate"] = float(row.get("success_rate", row.get("main_success_rate", 0.0)))
    row["reach_rate"] = float(row.get("reach_rate", 0.0))
    row["deadline_s"] = float(row.get("deadline_s", DEFAULT_FINAL_CFG.deadline_s))
    row["avg_total"] = float(row.get("avg_total", row.get("main_delay", float("nan"))))
    row["avg_prop"] = float(row.get("avg_prop", float("nan")))
    row["avg_tx"] = float(row.get("avg_tx", float("nan")))
    row["avg_comp"] = float(row.get("avg_comp", 0.0))
    row["avg_hops"] = float(row.get("avg_hops", float("nan")))
    row["compute_rate"] = 0.0
    row["main_delay"] = float(row.get("main_delay", row["avg_total"]))
    row["main_success_rate"] = float(row.get("main_success_rate", row["success_rate"]))
    return row


def run_three_grid_ddqn_route_only(
    grid_sizes=(10, 15, 20),
    train_episodes=3000,
    eval_episodes=100,
    max_steps=120,
    seed=0,
    eval_seed=2026,
    out_dir="ddqn_route_only_three_grids_results",
):
    """
    一次性训练并评估 10×10、15×15、20×20 三种规模下的不带计算 DDQN 路由基线。

    输出：
    - ddqn_route_only_three_grids_results/ddqn_route_only_three_grids_summary.csv
    - 每个规模各自的 history.npz
    """
    from pathlib import Path
    import json
    import pandas as pd
    import numpy as np
    from dynamic_env_utils_final import patch_global_task_params, set_all_global_seed

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    rows = []

    for g in grid_sizes:
        print("\n" + "#" * 90)
        print(f"Training + Evaluating DDQN-RouteOnly on grid_size={g}")
        print("#" * 90)

        DEFAULT_FINAL_CFG.grid_size = int(g)
        DEFAULT_FINAL_CFG.seed = int(seed)
        patch_global_task_params(DEFAULT_FINAL_CFG)
        set_all_global_seed(seed)

        grid_dir = out_path / f"grid{g}"
        grid_dir.mkdir(parents=True, exist_ok=True)

        (grid_dir / "config.json").write_text(
            json.dumps(DEFAULT_FINAL_CFG.__dict__, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        agent, hist = train_ddqn_route_only_final(
            grid_size=int(g),
            episodes=int(train_episodes),
            max_steps=int(max_steps),
            seed=int(seed),
            print_every=100,
        )

        metrics = eval_ddqn_route_only_final(
            agent,
            grid_size=int(g),
            episodes=int(eval_episodes),
            eval_seed=int(eval_seed),
            deadline=DEFAULT_FINAL_CFG.deadline_s,
            max_steps=int(max_steps),
        )

        row = _normalize_route_only_row(g, metrics)
        rows.append(row)

        np.savez(
            grid_dir / "history.npz",
            returns=np.asarray(hist.get("returns", []), dtype=float),
            steps=np.asarray(hist.get("steps", []), dtype=float),
            losses=np.asarray(hist.get("losses", []), dtype=float),
        )

        pd.DataFrame([row]).to_csv(
            grid_dir / f"ddqn_route_only_grid{g}_summary.csv",
            index=False,
            encoding="utf-8-sig",
        )

    df = pd.DataFrame(rows)
    columns = [
        "grid_size",
        "algorithm",
        "episodes",
        "success_rate",
        "reach_rate",
        "deadline_s",
        "avg_total",
        "avg_prop",
        "avg_tx",
        "avg_comp",
        "avg_hops",
        "compute_rate",
        "main_delay",
        "main_success_rate",
    ]
    df = df[columns]

    csv_path = out_path / "ddqn_route_only_three_grids_summary.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    try:
        df.to_excel(out_path / "ddqn_route_only_three_grids_summary.xlsx", index=False)
    except Exception as e:
        print(f"Excel 保存失败，可忽略；CSV 已保存。原因：{e}")

    print("\nFinal DDQN-RouteOnly Three-Grid Summary")
    print("=" * 100)
    print(df)
    print(f"结果已保存：{csv_path}")

    return df


if __name__ == "__main__":
    run_three_grid_ddqn_route_only(
        grid_sizes=(10, 15, 20),
        train_episodes=5000,
        eval_episodes=100,
        max_steps=120,
        seed=0,
        eval_seed=2026,
        out_dir="ddqn_route_only_three_grids_results",
    )
