"""Reproduce all assignment-3 experiments from the unmodified course simulator.

Run from the repository root:
    python assignment3/main.py --env-dir ../assignment3-data
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from model_based import ModelBasedAgent
from q_learning import QLearningAgent


STATES = [f'B{i}' for i in range(1, 10)]
ACTIONS = ['w', 'g', 'i1', 'i2']
TRAIN_SEED = 2026
EVAL_BASE = 100000
EVAL_EPISODES = 500
ONLINE_SEEDS = [1, 2, 3, 4, 5]
CHECK_SEEDS = [10000, 20000, 30000, 40000, 50000]
WINDOW = 50


def load_environment(directory):
    path = directory / 'glucose_env.py'
    if not path.is_file():
        raise FileNotFoundError(f'Place the original glucose_env.py in {directory}')
    spec = importlib.util.spec_from_file_location('course_glucose_env', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(agent, env_class, n_episodes=EVAL_EPISODES, seed_base=EVAL_BASE):
    """Greedy evaluation: post-action B3 observations / all executed steps."""
    returns, lengths = [], []
    target_steps = terminal_episodes = 0
    for episode in range(n_episodes):
        env = env_class(seed=seed_base + episode)
        state = env.reset()
        done = False  # A reset to B1 still requires an action, per section 2.2.
        total, steps = 0.0, 0
        while not done:
            next_state, reward, done, _ = env.step(agent.get_policy(state))
            total += reward
            steps += 1
            target_steps += next_state == 'B3'
            state = next_state
        terminal_episodes += state == 'B1'
        returns.append(total)
        lengths.append(steps)
    sd = float(np.std(returns, ddof=1)) if n_episodes > 1 else 0.0
    return {
        'episodes': n_episodes,
        'mean_return': float(np.mean(returns)),
        'return_sd': sd,
        'return_se': sd / np.sqrt(n_episodes),
        'b3_fraction': target_steps / sum(lengths),
        'b1_terminal_rate': terminal_episodes / n_episodes,
        'b3_steps': int(target_steps),
        'total_steps': sum(lengths),
        'b1_episodes': int(terminal_episodes),
        'mean_steps': float(np.mean(lengths)),
    }


def model_action_values(agent):
    # Independent expression for reporting the final Bellman action scores.
    return {s: {a: agent.get_reward(s, a) + agent.gamma * sum(
        p * agent.get_value(ns) for ns, p in agent.get_transition(s, a).items()
    ) for a in ACTIONS} for s in STATES}


def train_online(env_class, mode, seed, n_episodes):
    agent = QLearningAgent(STATES, ACTIONS, seed=10000 + seed)
    returns, lengths, failures = [], [], []
    for episode in range(n_episodes):
        # Separate action and simulator RNGs; same simulator seeds across modes.
        env = env_class(seed=1000000 * seed + episode)
        state, done = env.reset(), False
        total, steps = 0.0, 0
        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.update(state, action, reward, next_state, done)
            total += reward
            steps += 1
            state = next_state
        returns.append(total)
        lengths.append(steps)
        failures.append(state == 'B1')
        if mode == 'decay':
            agent.epsilon = max(agent.epsilon_min, agent.epsilon * agent.epsilon_decay)
    summary = {
        'seed': seed,
        'train_steps': sum(lengths),
        'last50_mean_return': float(np.mean(returns[-WINDOW:])),
        'last50_b1_rate': float(np.mean(failures[-WINDOW:])),
        'final_epsilon': agent.epsilon,
        'policy': {s: agent.get_policy(s) for s in STATES},
        'greedy_evaluation': evaluate(agent, env_class),
    }
    return np.asarray(returns), summary


def compare_training_seeds(env):
    """Supplement for analysis question 2; retain every preselected seed."""
    comparisons = []
    for seed in CHECK_SEEDS:
        data = env.collect_random_episodes(n_episodes=2000, seed=seed)
        mb = ModelBasedAgent(STATES, ACTIONS)
        mb.learn_model(data)
        mb.run_value_iteration()
        ql = QLearningAgent(STATES, ACTIONS)
        ql.learn(data)
        differences = [s for s in STATES[1:] if mb.get_policy(s) != ql.get_policy(s)]
        comparisons.append({
            'seed': seed, 'train_steps': sum(map(len, data)),
            'agreement': (8 - len(differences)) / 8, 'different_states': differences,
            'mb_policy': {s: mb.get_policy(s) for s in STATES},
            'ql_policy': {s: ql.get_policy(s) for s in STATES},
            'mb_evaluation': evaluate(mb, env.GlucoseEnv),
            'ql_evaluation': evaluate(ql, env.GlucoseEnv),
            'counts': {s: mb.counts[s] for s in differences},
            'mb_action_values': {s: model_action_values(mb)[s] for s in differences},
            'ql_action_values': {s: {a: ql.get_q_value(s, a) for a in ACTIONS} for s in differences},
        })
    return comparisons


def save_figure(fig, output, name):
    fig.savefig(output / f'{name}.png', dpi=180, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plot_visits(counts, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True,
                             gridspec_kw={'width_ratios': [2, 1]})
    matrix = np.array([[counts[s][a] for a in ACTIONS] for s in STATES])
    colors = ['#0072B2', '#E69F00', '#009E73', '#CC79A7']
    x = np.arange(len(STATES))
    for j, action in enumerate(ACTIONS):
        axes[0].bar(x + (j - 1.5) * .2, matrix[:, j], .2, label=action, color=colors[j])
    axes[0].set_xticks(x, STATES)
    axes[0].set_yscale('symlog', linthresh=1)
    axes[0].set_ylabel('Visit count (symlog scale)')
    axes[0].set_title('Counts for all 36 state-action pairs')
    axes[0].legend(ncol=4)
    axes[1].hist(matrix.ravel(), bins=[-.5, .5, 10.5, 50.5, 200.5, 1000.5, 5000.5],
                 color='#0072B2', edgecolor='white')
    axes[1].set_xscale('symlog', linthresh=1)
    axes[1].set_xlabel('Visit count (symlog scale)')
    axes[1].set_ylabel('Number of state-action pairs')
    axes[1].set_title(f'Coverage: {(matrix > 0).sum()}/36 pairs')
    save_figure(fig, output, 'visitation')


def plot_evaluation(rows, output):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    labels = ['MB\n500', 'MB\n1000', 'MB\n2000', 'QL\n2000']
    keys = ['mean_return', 'b3_fraction', 'b1_terminal_rate']
    titles = ['Undiscounted return', 'Time in B3 (%)', 'B1 termination (%)']
    for ax, key, title in zip(axes, keys, titles):
        scale = 1 if key == 'mean_return' else 100
        errors = [1.96 * r['evaluation']['return_se'] for r in rows] if scale == 1 else None
        values = [r['evaluation'][key] * scale for r in rows]
        bars = ax.bar(labels, values, yerr=errors, capsize=3,
                      color=['#56B4E9'] * 3 + ['#E69F00'])
        ax.set_title(title)
        ax.bar_label(bars, fmt='%.1f', padding=5, fontsize=9)
        ax.margins(y=.25)
        if scale == 100:
            ax.set_ylim(0, 100 if key == 'b3_fraction' else max(1, max(values) * 1.3))
        ax.set_xlabel('Method / training episodes')
    fig.suptitle('500 held-out episodes; return error bars: approximate 95% CI')
    save_figure(fig, output, 'evaluation')


def plot_online(curves, output):
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, constrained_layout=True,
                             gridspec_kw={'height_ratios': [3, 1]})
    colors = {'fixed': '#0072B2', 'decay': '#D55E00'}
    n = curves['fixed'].shape[1]
    x = np.arange(WINDOW, n + 1)
    for mode, values in curves.items():
        smooth = np.array([np.convolve(row, np.ones(WINDOW) / WINDOW, mode='valid')
                           for row in values])
        mean, sd = smooth.mean(axis=0), smooth.std(axis=0, ddof=1)
        axes[0].plot(x, mean, label=mode, color=colors[mode], lw=1.8)
        axes[0].fill_between(x, mean - sd, mean + sd, color=colors[mode], alpha=.18)
        epsilon = np.full(n, .3) if mode == 'fixed' else np.maximum(.05, .3 * .995**np.arange(n))
        axes[1].plot(np.arange(1, n + 1), epsilon, color=colors[mode], label=mode)
    axes[0].set_ylabel('Training return (undiscounted)')
    axes[0].set_title('Online exploration: trailing window 50; mean +/- SD over 5 seeds')
    axes[0].legend()
    axes[1].set_ylabel(r'$\epsilon$')
    axes[1].set_xlabel('Training episode')
    for ax in axes:
        ax.grid(alpha=.2)
    save_figure(fig, output, 'online_exploration')


def markdown_table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(map(str, headers)) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |'] +
                     ['| ' + ' | '.join(map(str, row)) + ' |' for row in rows])


def write_tables(result, path):
    rows = result['offline']
    mb, ql = rows[2], rows[3]
    sections = ['# Automatically reproduced experiment tables',
                '## Offline evaluation', markdown_table(
                    ['Method', 'Episodes', 'Return mean', 'Return SD', 'B3 %', 'B1 %', 'Mean steps'],
                    [[r['method'], r['train_episodes'], f"{r['evaluation']['mean_return']:.4f}",
                      f"{r['evaluation']['return_sd']:.4f}", f"{100*r['evaluation']['b3_fraction']:.4f}",
                      f"{100*r['evaluation']['b1_terminal_rate']:.2f}",
                      f"{r['evaluation']['mean_steps']:.3f}"] for r in rows]),
                '## Model values and policies', markdown_table(
                    ['State', 'V (MB)', 'MB policy', 'QL policy'],
                    [[s, f"{mb['values'][s]:.6f}", mb['policy'][s], ql['policy'][s]] for s in STATES]),
                '## Q-learning table', markdown_table(['State', *ACTIONS],
                    [[s, *[f"{ql['q_values'][s][a]:.6f}" for a in ACTIONS]] for s in STATES]),
                '## Model action scores', markdown_table(['State', *ACTIONS],
                    [[s, *[f"{mb['action_values'][s][a]:.6f}" for a in ACTIONS]] for s in STATES]),
                '## Visits', markdown_table(['State', *ACTIONS],
                    [[s, *[result['counts'][s][a] for a in ACTIONS]] for s in STATES]),
                '## Online runs (final greedy evaluation uses 500 episodes each)', markdown_table(
                    ['Mode', 'Seed', 'Train steps', 'Last 50 return', 'Greedy return', 'B3 %', 'B1 %'],
                    [[mode, run['seed'], run['train_steps'], f"{run['last50_mean_return']:.4f}",
                      f"{run['greedy_evaluation']['mean_return']:.4f}",
                      f"{100*run['greedy_evaluation']['b3_fraction']:.4f}",
                      f"{100*run['greedy_evaluation']['b1_terminal_rate']:.2f}"]
                     for mode, runs in result['online'].items() for run in runs]),
                '## Supplement: separate training seeds', markdown_table(
                    ['Seed', 'Agreement %', 'Different states', 'MB return', 'QL return', 'QL B1 %'],
                    [[r['seed'], 100*r['agreement'], ', '.join(r['different_states']) or 'none',
                      f"{r['mb_evaluation']['mean_return']:.4f}",
                      f"{r['ql_evaluation']['mean_return']:.4f}",
                      f"{100*r['ql_evaluation']['b1_terminal_rate']:.2f}"]
                     for r in result['training_seed_check']])]
    path.write_text('\n\n'.join(sections) + '\n', encoding='utf-8-sig')


def run(args):
    env, env_hash = load_environment(args.env_dir)
    figures = args.output_dir / 'figures'
    results = args.output_dir / 'results'
    figures.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})

    # The provided public collector generates one shared, ordered dataset.
    data = env.collect_random_episodes(n_episodes=2000, seed=TRAIN_SEED)
    data_hash = hashlib.sha256(json.dumps(data, separators=(',', ':')).encode()).hexdigest()
    result = {
        'configuration': {'train_seed': TRAIN_SEED, 'eval_seed_base': EVAL_BASE,
                          'eval_episodes': EVAL_EPISODES, 'gamma': .9, 'alpha': .5,
                          'online_episodes': args.online_episodes, 'online_seeds': ONLINE_SEEDS,
                          'supplementary_training_seeds': CHECK_SEEDS,
                          'window': WINDOW, 'epsilon': .3, 'epsilon_decay': .995, 'epsilon_min': .05,
                          'python': platform.python_version(), 'numpy': np.__version__,
                          'matplotlib': matplotlib.__version__, 'environment_sha256': env_hash,
                          'dataset_sha256': data_hash},
        'transitions': sum(map(len, data)), 'offline': [],
    }
    for budget in [500, 1000, 2000]:
        agent = ModelBasedAgent(STATES, ACTIONS)
        agent.learn_model(data[:budget])
        agent.run_value_iteration()
        action_values = model_action_values(agent)
        row = {'method': 'MB', 'train_episodes': budget,
               'train_steps': sum(map(len, data[:budget])),
               'evaluation': evaluate(agent, env.GlucoseEnv),
               'values': {s: agent.get_value(s) for s in STATES},
               'policy': {s: agent.get_policy(s) for s in STATES},
               'action_values': action_values, 'iterations': agent.iterations,
               'min_visits': min(n for row in agent.counts.values() for n in row.values()),
               'unvisited_pairs': sum(n == 0 for row in agent.counts.values() for n in row.values()),
               'final_delta': agent.deltas[-1],
               'bellman_residual': max(abs(max(action_values[s].values()) - agent.get_value(s)) for s in STATES)}
        result['offline'].append(row)
    result['counts'] = agent.counts
    result['b4_model'] = {a: {'reward': agent.get_reward('B4', a),
                             'transition': agent.get_transition('B4', a)} for a in ACTIONS}
    ql = QLearningAgent(STATES, ACTIONS)
    ql.learn(data)
    result['offline'].append({'method': 'QL', 'train_episodes': 2000,
                              'train_steps': result['transitions'],
                              'evaluation': evaluate(ql, env.GlucoseEnv),
                              'policy': {s: ql.get_policy(s) for s in STATES},
                              'q_values': {s: {a: ql.get_q_value(s, a) for a in ACTIONS} for s in STATES}})
    result['policy_agreement'] = sum(agent.get_policy(s) == ql.get_policy(s) for s in STATES[1:]) / 8
    print(f"Offline dataset: 2000 episodes / {result['transitions']} transitions", flush=True)
    result['training_seed_check'] = compare_training_seeds(env)
    print('Supplementary training seeds: 5 comparisons completed', flush=True)

    result['online'], curves = {}, {}
    for mode in ['fixed', 'decay']:
        returns, summaries = [], []
        for seed in ONLINE_SEEDS:
            values, summary = train_online(env.GlucoseEnv, mode, seed, args.online_episodes)
            returns.append(values)
            summaries.append(summary)
        result['online'][mode] = summaries
        curves[mode] = np.array(returns)
        print(f'Online {mode}: {len(summaries)} seeds completed', flush=True)
    plot_visits(result['counts'], figures)
    plot_evaluation(result['offline'], figures)
    plot_online(curves, figures)
    (results / 'summary.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    write_tables(result, results / 'tables.md')
    for row in result['offline']:
        stats = row['evaluation']
        print(f"{row['method']} {row['train_episodes']}: return={stats['mean_return']:.4f}, "
              f"B3={stats['b3_fraction']:.2%}, B1={stats['b1_terminal_rate']:.2%}")
    print(f"Policy agreement (B2-B9): {result['policy_agreement']:.1%}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-dir', type=Path, default=Path.cwd(),
                        help='Directory containing the original course glucose_env.py')
    parser.add_argument('--output-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--online-episodes', type=int, default=2000)
    arguments = parser.parse_args()
    if arguments.online_episodes < WINDOW:
        parser.error(f'--online-episodes must be at least {WINDOW}')
    run(arguments)
