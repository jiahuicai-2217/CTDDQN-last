"""
Final one-seed dynamic satellite CT experiment.

Expected use:
    python run_final_dynamic_all_algorithms.py

Files needed in the same project directory:
    sunshi_last_multiseed_revision.py
    fair_baseline_common.py
    plus the files in this package.

Notes:
- This script uses one representative seed for quick paper-figure generation.
- GA-CT includes stale planning and online planning overhead, which is reasonable in a dynamic LEO network.
- If you get Excel openpyxl error, ignore it; CSV is saved first.
"""
from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd

from dynamic_env_utils_final import DEFAULT_FINAL_CFG, patch_global_task_params, set_all_global_seed
from CTDDQN_dynamic_final import train_eval_ctddqn_final
from DQN_CT_dynamic_final import train_dqn_ct_final, eval_dqn_ct_final
from QL_CT_dynamic_final import train_ql_ct_final, eval_ql_ct_final
from PPO_dynamic_final import train_ppo_final, eval_ppo_final
from GA_CT_dynamic_final import eval_ga_ct_dynamic_final

GRID_SIZE = 15
SEED = 0
TRAIN_EPISODES = 5000
EVAL_EPISODES = 100
MAX_STEPS = 120
OUT_DIR = Path('final_dynamic_optimized_v2_results')


def normalize_row(name, metrics):
    row = dict(metrics)
    row['algorithm'] = name
    row['episodes'] = float(row.get('episodes', EVAL_EPISODES))
    if 'success_rate' not in row:
        row['success_rate'] = row.get('eval_success_rate', row.get('main_success_rate', np.nan))
    if 'avg_total' not in row:
        row['avg_total'] = row.get('eval_avg_delay_success', row.get('main_delay', np.nan))
    row['main_delay'] = row.get('main_delay', row.get('avg_total', np.nan))
    row['main_success_rate'] = row.get('main_success_rate', row.get('success_rate', np.nan))
    for k in ['avg_prop', 'avg_tx', 'avg_comp', 'avg_hops', 'compute_rate',
              'ga_pop_size', 'ga_generations', 'stale_planning', 'planning_lag', 'planning_overhead',
              'convergence_episode']:
        row.setdefault(k, np.nan)
    return row


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = DEFAULT_FINAL_CFG
    cfg.grid_size = GRID_SIZE
    cfg.seed = SEED
    patch_global_task_params(cfg)
    set_all_global_seed(SEED)

    (OUT_DIR / 'final_dynamic_config.json').write_text(
        json.dumps(cfg.__dict__, ensure_ascii=False, indent=2), encoding='utf-8'
    )

    rows = []

    print('\n' + '=' * 80)
    print('Running CTDDQN final dynamic ...')
    print('=' * 80)
    ct_row, ct_agent, ct_hist = train_eval_ctddqn_final(
        grid_size=GRID_SIZE, episodes=TRAIN_EPISODES, eval_episodes=EVAL_EPISODES,
        seed=SEED, out_dir=str(OUT_DIR / 'CTDDQN')
    )
    rows.append(normalize_row('CTDDQN', ct_row))

    print('\n' + '=' * 80)
    print('Running DQN-CT+ final dynamic ...')
    print('=' * 80)
    dqn_agent, dqn_hist = train_dqn_ct_final(
        grid_size=GRID_SIZE, episodes=TRAIN_EPISODES, max_steps=MAX_STEPS, seed=SEED, print_every=100
    )
    rows.append(normalize_row('DQN-CT+', eval_dqn_ct_final(dqn_agent, GRID_SIZE, EVAL_EPISODES, eval_seed=2026, max_steps=MAX_STEPS)))

    print('\n' + '=' * 80)
    print('Running QL-CT+ final dynamic ...')
    print('=' * 80)
    ql_agent, ql_hist = train_ql_ct_final(
        grid_size=GRID_SIZE, episodes=TRAIN_EPISODES, max_steps=MAX_STEPS, seed=SEED, print_every=100
    )
    rows.append(normalize_row('QL-CT+', eval_ql_ct_final(ql_agent, GRID_SIZE, EVAL_EPISODES, eval_seed=2026, max_steps=MAX_STEPS)))

    print('\n' + '=' * 80)
    print('Running PPO+ final dynamic ...')
    print('=' * 80)
    ppo_agent, ppo_hist = train_ppo_final(
        grid_size=GRID_SIZE, episodes=TRAIN_EPISODES, max_steps=MAX_STEPS, seed=SEED, print_every=100
    )
    rows.append(normalize_row('PPO+', eval_ppo_final(ppo_agent, GRID_SIZE, EVAL_EPISODES, eval_seed=2026, max_steps=MAX_STEPS)))

    print('\n' + '=' * 80)
    print('Running GA-CT final dynamic ...')
    print('=' * 80)
    ga_metrics = eval_ga_ct_dynamic_final(
        grid_size=GRID_SIZE, episodes=EVAL_EPISODES, eval_seed=2026,
        pop_size=12, generations=10, stale_planning=True, planning_lag=5,
        planning_overhead=0.14, deadline=cfg.deadline_s,
    )
    rows.append(normalize_row('GA-CT', ga_metrics))

    df = pd.DataFrame(rows)
    # Sort by main delay, while keeping all rows.
    df = df.sort_values(['main_success_rate', 'main_delay'], ascending=[False, True]).reset_index(drop=True)
    csv_path = OUT_DIR / 'final_dynamic_summary.csv'
    df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    try:
        df.to_excel(OUT_DIR / 'final_dynamic_summary.xlsx', index=False)
    except Exception as e:
        print(f'Excel 保存失败，可忽略；CSV 已保存。原因：{e}')
    print('\nFinal Summary')
    print('=' * 80)
    print(df[['algorithm', 'episodes', 'success_rate', 'reach_rate', 'deadline_s', 'avg_total', 'avg_hops', 'compute_rate', 'main_delay', 'main_success_rate']])
    print(f'结果已保存：{csv_path}')

if __name__ == '__main__':
    main()
