from __future__ import annotations
from collections import deque
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from sunshi_last_multiseed_revision import FixedQNet, set_global_seed, link_delays
from fair_baseline_common import sample_pair, _valid_actions
from dynamic_env_utils_final import build_dynamic_env, reset_episode_internal_flags, DEFAULT_FINAL_CFG
from dynamic_eval_utils_final import evaluate_agent_deadline


class DQNCTFinalAgent:
    def __init__(self, state_size=21, action_size=5, lr=5e-5, gamma=0.95,
                 eps_start=1.0, eps_min=0.03, eps_decay=0.9996,
                 batch_size=256, tau=0.001, replay_size=100000):
        self.gamma = gamma
        self.epsilon = eps_start
        self.epsilon_min = eps_min
        self.epsilon_decay = eps_decay
        self.batch_size = batch_size
        self.tau = tau
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"[DQN-CT+] Using device: {self.device}")
        self.q_network = FixedQNet(state_size, action_size).to(self.device)
        self.target_network = FixedQNet(state_size, action_size).to(self.device)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = optim.Adam(self.q_network.parameters(), lr=lr)
        self.memory = deque(maxlen=replay_size)
        self.action_size = action_size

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

    def remember(self, state, action, reward, next_state, done, valid_next):
        self.memory.append((state, action, reward, next_state, done, list(valid_next)))

    def replay(self):
        if len(self.memory) < self.batch_size:
            return 0.0
        batch = random.sample(self.memory, self.batch_size)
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
            for i, acts in enumerate(vnext):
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
            for tp, qp in zip(self.target_network.parameters(), self.q_network.parameters()):
                tp.copy_(self.tau * qp + (1.0 - self.tau) * tp)
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay
        return float(loss.item())


def _shape_reward(env, old_node, new_node, dest, visited_before, raw_reward,
                  comp_lat_step, link_lat_step, old_df, new_df):
    reward = float(raw_reward)
    # prevent detours and loops
    if new_node in visited_before:
        reward -= 0.85
    if new_node == old_node:
        reward -= 0.65
    # latency pressure
    reward -= 0.60 * float(link_lat_step) / 5.0
    reward -= 0.25 * float(comp_lat_step) / 5.0
    # encourage useful compression, but not too much
    if new_df < old_df:
        reward += 0.95
    # directional progress
    oi, oj = env._get_grid_position(old_node)
    ni, nj = env._get_grid_position(new_node)
    di, dj = env._get_grid_position(dest)
    old_md = abs(oi - di) + abs(oj - dj)
    new_md = abs(ni - di) + abs(nj - dj)
    reward += 0.20 * (old_md - new_md)
    if new_node == dest:
        reward += 4.0
    return float(np.clip(reward, -6.0, 6.0))


def train_dqn_ct_final(grid_size=15, episodes=3000, max_steps=150, seed=0, print_every=100):
    set_global_seed(seed)
    agent = DQNCTFinalAgent()
    rng = random.Random(seed)
    ep_returns, ep_steps, ep_losses = [], [], []
    for ep in range(episodes):
        env = build_dynamic_env(grid_size=grid_size, seed=seed, episode_idx=ep // 2)
        reset_episode_internal_flags(env)
        start, dest = sample_pair(env, rng)
        cur = start
        visited = {start}
        has_compute = False
        compute_node = None
        data_factor = 1.0
        state = env.get_state(cur, dest, visited, 0, has_compute=has_compute, data_factor=data_factor)
        total_reward, total_loss, n_updates = 0.0, 0.0, 0
        for step in range(max_steps):
            prev2 = getattr(env, '_prev2_node', None)
            valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)
            action = agent.act(state, training=True, valid=valid)
            old_node, old_df = cur, data_factor
            old_visited = set(visited)
            (next_state, reward, done, cur, visited,
             has_compute, compute_node, comp_lat_step, link_lat_step, data_factor) = env.step(
                cur, action, dest, visited, step,
                has_compute=has_compute, compute_node=compute_node, data_factor=data_factor)
            reward = _shape_reward(env, old_node, cur, dest, old_visited, reward,
                                   comp_lat_step, link_lat_step, old_df, data_factor)
            prev2_next = getattr(env, '_prev2_node', None)
            valid_next = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2_next)
            agent.remember(state, action, reward, next_state, done, valid_next)
            state = next_state
            total_reward += reward
            if len(agent.memory) >= agent.batch_size:
                total_loss += agent.replay(); n_updates += 1
            if done:
                break
        ep_returns.append(total_reward)
        ep_steps.append(step + 1)
        ep_losses.append(total_loss / n_updates if n_updates else float('nan'))
        if (ep + 1) % print_every == 0 or ep == 0:
            print(f'[DQN-CT+][seed={seed}] ep={ep+1}/{episodes} return={np.mean(ep_returns[-print_every:]):.3f} eps={agent.epsilon:.4f}')
    return agent, {'returns': ep_returns, 'steps': ep_steps, 'losses': ep_losses}


def eval_dqn_ct_final(agent, grid_size=15, episodes=100, eval_seed=2026, deadline=None, max_steps=120):
    def action_fn(agent, env, state, valid, current_node, dest, has_compute, data_factor):
        return agent.act(state, training=False, valid=valid)
    return evaluate_agent_deadline(
        agent, action_fn, grid_size=grid_size, episodes=episodes, eval_seed=eval_seed,
        max_steps=max_steps, deadline=deadline or DEFAULT_FINAL_CFG.deadline_s, name='DQN-CT+'
    )

if __name__ == '__main__':
    a, h = train_dqn_ct_final(episodes=300)
    print(eval_dqn_ct_final(a))
