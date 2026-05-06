from __future__ import annotations
import random
from collections import defaultdict
import numpy as np

from sunshi_last_multiseed_revision import set_global_seed
from fair_baseline_common import sample_pair, _valid_actions
from dynamic_env_utils_final import build_dynamic_env, reset_episode_internal_flags, DEFAULT_FINAL_CFG
from dynamic_eval_utils_final import evaluate_agent_deadline


class QLCTFinalAgent:
    def __init__(self, alpha=0.30, gamma=0.95, eps_start=1.0, eps_end=0.03,
                 eps_decay_steps=2500, seed=0, heuristic_mix_eval=True):
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.eps_start = float(eps_start)
        self.eps_end = float(eps_end)
        self.eps_decay_steps = int(eps_decay_steps)
        self.rng = random.Random(seed)
        self.steps = 0
        self.q = defaultdict(float)
        self.heuristic_mix_eval = bool(heuristic_mix_eval)

    def epsilon(self, training=True):
        if not training:
            return 0.0
        t = min(1.0, self.steps / max(1, self.eps_decay_steps))
        return self.eps_start + t * (self.eps_end - self.eps_start)

    def state_key(self, env, current_node, dest_node, has_compute, data_factor):
        ci, cj = env._get_grid_position(current_node)
        di, dj = env._get_grid_position(dest_node)
        df_flag = 0 if float(data_factor) > 0.6 else 1
        # coarser but robust state: relative direction and node type
        return (int(np.sign(di - ci)), int(np.sign(dj - cj)),
                min(abs(di - ci), 4), min(abs(dj - cj), 4),
                1 if current_node >= env.num_sats else 0,
                1 if dest_node >= env.num_sats else 0,
                int(has_compute), df_flag)

    def _heuristic_action(self, env, current_node, dest, valid_actions, has_compute, data_factor):
        # Prefer useful compute if available and not too frequent.
        if (4 in valid_actions) and (not has_compute) and data_factor > 0.6:
            try:
                best_node, best_time, t_no = env.pick_best_compute_node(current_node, dest, data_factor, k_hop=3, topk=8)
                if best_node is not None and (t_no - best_time) > 0.006:
                    return 4
            except Exception:
                pass
        ci, cj = env._get_grid_position(current_node)
        di, dj = env._get_grid_position(dest)
        prefs = []
        if di < ci: prefs.append(0)
        if dj > cj: prefs.append(1)
        if di > ci: prefs.append(2)
        if dj < cj: prefs.append(3)
        for a in prefs:
            if a in valid_actions:
                return int(a)
        return int(valid_actions[0])

    def act(self, env, s, current_node, dest, valid_actions, has_compute, data_factor, training=True):
        self.steps += 1
        if training and self.rng.random() < self.epsilon(training=True):
            # guided exploration
            if self.rng.random() < 0.55:
                return self._heuristic_action(env, current_node, dest, valid_actions, has_compute, data_factor)
            return int(self.rng.choice(valid_actions))
        qvals = [self.q[(s, int(a))] for a in valid_actions]
        best_a = int(valid_actions[int(np.argmax(qvals))])
        if (not training) and self.heuristic_mix_eval:
            # If Q is uninformative, use a safe direction heuristic.
            if max(qvals) - min(qvals) < 0.20:
                return self._heuristic_action(env, current_node, dest, valid_actions, has_compute, data_factor)
        return best_a

    def update(self, s, a, r, s2, done, valid_next):
        qsa = self.q[(s, int(a))]
        if done or (not valid_next):
            target = float(r)
        else:
            target = float(r) + self.gamma * max(self.q[(s2, int(ap))] for ap in valid_next)
        self.q[(s, int(a))] = qsa + self.alpha * (target - qsa)


def _shape_reward(env, old_node, new_node, dest, visited_before, reward, step_count):
    oi, oj = env._get_grid_position(old_node)
    ni, nj = env._get_grid_position(new_node)
    di, dj = env._get_grid_position(dest)
    old_md = abs(oi - di) + abs(oj - dj)
    new_md = abs(ni - di) + abs(nj - dj)
    reward += 0.35 * (old_md - new_md)
    if new_node in visited_before:
        reward -= 0.65
    if new_node == old_node:
        reward -= 0.65
    if new_node == dest:
        reward += 5.0
    if step_count > 40:
        reward -= 0.2
    return float(np.clip(reward, -5.0, 5.0))


def train_ql_ct_final(grid_size=15, episodes=3000, max_steps=150, seed=0, print_every=100):
    set_global_seed(seed)
    agent = QLCTFinalAgent(seed=seed, eps_decay_steps=max(2000, int(episodes * 0.75)))
    rng = random.Random(seed)
    ep_returns, ep_steps = [], []
    for ep in range(episodes):
        env = build_dynamic_env(grid_size=grid_size, seed=seed, episode_idx=ep // 2)
        reset_episode_internal_flags(env)
        start, dest = sample_pair(env, rng)
        cur = start
        visited = {start}
        has_compute = False
        compute_node = None
        data_factor = 1.0
        total_reward = 0.0
        for step in range(max_steps):
            prev2 = getattr(env, '_prev2_node', None)
            valid = _valid_actions(env, cur, has_compute, data_factor, prev2=prev2)
            s = agent.state_key(env, cur, dest, has_compute, data_factor)
            action = agent.act(env, s, cur, dest, valid, has_compute, data_factor, training=True)
            old_node = cur; old_visited = set(visited)
            (next_state, reward, done, next_node, visited,
             has_compute2, compute_node2, comp_lat_step, link_lat_step, data_factor2) = env.step(
                cur, action, dest, visited, step,
                has_compute=has_compute, compute_node=compute_node, data_factor=data_factor)
            reward = _shape_reward(env, old_node, next_node, dest, old_visited, float(reward), step)
            prev2_next = getattr(env, '_prev2_node', None)
            valid_next = _valid_actions(env, next_node, has_compute2, data_factor2, prev2=prev2_next)
            s2 = agent.state_key(env, next_node, dest, has_compute2, data_factor2)
            agent.update(s, action, reward, s2, done, valid_next)
            cur, has_compute, compute_node, data_factor = next_node, has_compute2, compute_node2, data_factor2
            total_reward += reward
            if done:
                break
        ep_returns.append(total_reward); ep_steps.append(step + 1)
        if (ep + 1) % print_every == 0 or ep == 0:
            print(f'[QL-CT+][seed={seed}] ep={ep+1}/{episodes} return={np.mean(ep_returns[-print_every:]):.3f} eps={agent.epsilon(True):.4f}')
    return agent, {'returns': ep_returns, 'steps': ep_steps}


def eval_ql_ct_final(agent, grid_size=15, episodes=100, eval_seed=2026, deadline=None, max_steps=120):
    def action_fn(agent, env, state, valid, current_node, dest, has_compute, data_factor):
        s = agent.state_key(env, current_node, dest, has_compute, data_factor)
        return agent.act(env, s, current_node, dest, valid, has_compute, data_factor, training=False)
    return evaluate_agent_deadline(
        agent, action_fn, grid_size=grid_size, episodes=episodes, eval_seed=eval_seed,
        max_steps=max_steps, deadline=deadline or DEFAULT_FINAL_CFG.deadline_s, name='QL-CT+'
    )

if __name__ == '__main__':
    a, h = train_ql_ct_final(episodes=300)
    print(eval_ql_ct_final(a))
