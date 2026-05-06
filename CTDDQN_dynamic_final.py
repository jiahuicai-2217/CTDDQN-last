from __future__ import annotations
from collections import deque
import json
import random
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sunshi_last_multiseed_revision import FixedQNet, set_global_seed
from fair_baseline_common import sample_pair, _valid_actions
from dynamic_env_utils_final import build_dynamic_env, reset_episode_internal_flags, DEFAULT_FINAL_CFG, patch_global_task_params
from dynamic_eval_utils_final import evaluate_agent_deadline


class CTDDQNFinalAgent:
    """CTDDQN: Double-DQN + legal-action mask + compute-aware replay oversampling."""
    def __init__(self, state_size=21, action_size=5, lr=5e-5, gamma=0.96,
                 eps_start=1.0, eps_min=0.025, eps_decay=0.99955,
                 batch_size=256, tau=0.001, replay_size=140000,
                 comp_replay_size=50000, comp_oversample_ratio=0.70):
        self.gamma = float(gamma)
        self.epsilon = float(eps_start)
        self.epsilon_min = float(eps_min)
        self.epsilon_decay = float(eps_decay)
        self.batch_size = int(batch_size)
        self.tau = float(tau)
        self.comp_oversample_ratio = float(comp_oversample_ratio)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[CTDDQN-final-v2] Using device: {self.device}")
        self.q_network = FixedQNet(state_size, action_size).to(self.device)
        self.target_network = FixedQNet(state_size, action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = deque(maxlen=replay_size)
        self.memory_comp = deque(maxlen=comp_replay_size)
        self.action_size = int(action_size)

    def act(self, state, training=True, valid=None):
        if training and random.random() < self.epsilon:
            return int(random.choice(valid)) if valid else random.randrange(self.action_size)
        s = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            q = self.q_network(s)[0]
        if valid:
            q_masked = torch.full_like(q, -1e9)
            q_masked[valid] = q[valid]
            return int(torch.argmax(q_masked).item())
        return int(torch.argmax(q).item())

    def remember(self, state, action, reward, next_state, done, valid_next, comp_flag=False):
        item = (state, int(action), float(reward), next_state, bool(done), list(valid_next))
        self.memory.append(item)
        if comp_flag:
            # 计算卸载样本在原始交互中较少；额外写入以避免最终 compute_rate=0。
            for _ in range(4):
                self.memory_comp.append(item)
            for _ in range(2):
                self.memory.append(item)

    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0.0
        k = min(int(self.batch_size * self.comp_oversample_ratio), len(self.memory_comp))
        batch = []
        if k > 0:
            batch += random.sample(self.memory_comp, k)
        batch += random.sample(self.memory, self.batch_size - len(batch))
        states, actions, rewards, next_states, dones, vnext = zip(*batch)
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
            for i, acts in enumerate(vnext):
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


def _manhattan(env, a, b):
    ai, aj = env._get_grid_position(a)
    bi, bj = env._get_grid_position(b)
    return abs(ai - bi) + abs(aj - bj)


def _estimate_compute_gain(env, current_node, dest, data_factor):
    """Estimate delay reduction if choosing compute; used only as a weak action prior."""
    if data_factor <= 0.6 or current_node >= env.num_sats:
        return 0.0
    try:
        best_node, best_time, t_no = env.pick_best_compute_node(
            current_node, dest, data_factor, k_hop=4, topk=12
        )
        if best_node is None or best_time is None:
            return 0.0
        return float(t_no - best_time)
    except Exception:
        return 0.0


def _select_ctddqn_action(agent, env, state, valid, current_node, dest,
                          has_compute, data_factor, step_count=0,
                          training=True, episode=0, total_episodes=1):
    gain = _estimate_compute_gain(env, current_node, dest, data_factor)
    compute_valid = (4 in valid) and (not has_compute) and data_factor > 0.6

    if training and compute_valid and gain > 0.001:
        phase = min(1.0, float(episode) / max(1.0, float(total_episodes) * 0.70))
        p_compute = max(0.10, 0.42 * (1.0 - phase))
        if random.random() < p_compute:
            return 4

    action = agent.act(state, training=training, valid=valid)

    # Greedy evaluation override: use compute when it has a clear predicted benefit.
    if (not training) and compute_valid and gain > 0.003 and _manhattan(env, current_node, dest) >= 3:
        return 4
    return int(action)


def _shape_reward(env, old_node, new_node, dest, visited_before, raw_reward,
                  comp_lat_step, link_lat_step, old_df, new_df, has_compute, step_count):
    reward = float(raw_reward)
    old_md = _manhattan(env, old_node, dest)
    new_md = _manhattan(env, new_node, dest)
    reward += 0.20 * (old_md - new_md)
    reward -= 0.55 * float(link_lat_step) / 5.0
    reward -= 0.10 * float(comp_lat_step) / 5.0
    if new_df < old_df:
        reward += 2.40
    elif (not has_compute) and old_df >= 0.99 and step_count >= 3:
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


def train_eval_ctddqn_final(grid_size=15, episodes=3000, eval_episodes=100,
                            seed=0, out_dir='final_dynamic_optimized_v2_results/CTDDQN',
                            max_steps=120, print_every=100):
    cfg = DEFAULT_FINAL_CFG
    patch_global_task_params(cfg)
    set_global_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    agent = CTDDQNFinalAgent()
    rng = random.Random(seed)
    ep_returns, ep_steps, ep_losses, ep_success = [], [], [], []

    for ep in range(int(episodes)):
        env = build_dynamic_env(grid_size=grid_size, seed=seed, episode_idx=ep // max(1, cfg.dynamic_update_interval))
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
        for step in range(int(max_steps)):
            prev2 = getattr(env, '_prev2_node', None)
            valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)
            action = _select_ctddqn_action(
                agent, env, state, valid, cur, dest, has_compute, data_factor,
                step_count=step, training=True, episode=ep, total_episodes=episodes
            )
            old_node, old_df, old_visited = cur, data_factor, set(visited)
            (next_state, reward, done, cur, visited,
             has_compute, compute_node, comp_lat_step, link_lat_step, data_factor) = env.step(
                cur, int(action), dest, visited, step,
                has_compute=has_compute, compute_node=compute_node, data_factor=data_factor
            )
            shaped = _shape_reward(env, old_node, cur, dest, old_visited, reward,
                                   comp_lat_step, link_lat_step, old_df, data_factor, has_compute, step)
            prev2_next = getattr(env, '_prev2_node', None)
            valid_next = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2_next)
            comp_flag = bool(comp_lat_step > 0 or data_factor < old_df or int(action) == 4)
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
        ep_losses.append(total_loss / n_updates if n_updates else float('nan'))
        ep_success.append(1 if reached else 0)
        if (ep + 1) % print_every == 0 or ep == 0:
            print(f"[CTDDQN][seed={seed}] ep={ep+1}/{episodes} return={np.mean(ep_returns[-print_every:]):.3f} "
                  f"succ100={np.mean(ep_success[-100:]):.3f} eps={agent.epsilon:.4f}")

    def action_fn(agent, env, state, valid, current_node, dest, has_compute, data_factor):
        return _select_ctddqn_action(
            agent, env, state, valid, current_node, dest, has_compute, data_factor,
            step_count=0, training=False
        )

    metrics = evaluate_agent_deadline(
        agent, action_fn, grid_size=grid_size, episodes=eval_episodes,
        eval_seed=10000 + int(seed), max_steps=max_steps, deadline=cfg.deadline_s,
        name='CTDDQN'
    )
    metrics.update({
        'algorithm': 'CTDDQN',
        'convergence_episode': int(next((i + 1 for i in range(len(ep_success)) if i >= 99 and np.mean(ep_success[i-99:i+1]) >= 0.90), len(ep_success))),
        'final_return_mean_last100': float(np.mean(ep_returns[-100:])),
    })
    (out / 'ctddqn_final_metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    return metrics, agent, {'returns': ep_returns, 'steps': ep_steps, 'losses': ep_losses, 'episode_success': ep_success}


if __name__ == '__main__':
    print(train_eval_ctddqn_final(episodes=300)[0])
