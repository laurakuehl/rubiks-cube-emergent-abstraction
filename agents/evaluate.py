"""Evaluation script for emergent language cube agents.

Loads a trained checkpoint and runs evaluation on held-out validation circuits.
Reports overall success rate, then focuses behavioral analysis on successful
anti-diagonal episodes. Main-diagonal behaviour is dominated by a weight-sharing
artefact (see paper Section 6.2) and is excluded from all protocol analysis.

Key behavioural finding: agents adopt a *search-by-elimination* strategy.
They cycle each candidate operator exactly 4 times (period = identity), observe
the cube state, then switch to the next candidate.  Only the final partial run
(1 or 3 steps) actually changes the cube.  Noop phases serve as a transition
marker between the search and commit phases.

All behavioral metrics are computed PER-EPISODE first, then aggregated with
robust statistics (median + IQR, winsorized means) to handle long-tail outliers.

Usage:
    python -m agents.evaluate --checkpoint_path path/to/agent.pt
    python -m agents.evaluate --checkpoint_path path/to/agent.pt --episodes 8192 --device cpu
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from cube_env import CubeEnv, CircuitSampler, NOOP, OPERATORS
from .agent import SharedAgent


# ── Data structures ──────────────────────────────────────────────

@dataclass
class EpisodeTrace:
    success: bool = False
    move_count: int = 0
    total_steps: int = 0
    alice_messages: list = field(default_factory=list)
    bob_messages: list = field(default_factory=list)
    alice_actions: list = field(default_factory=list)
    bob_actions: list = field(default_factory=list)
    noop_pattern: str = ''


# ── Batched rollout ──────────────────────────────────────────────

def play_batch_eval_detailed(
    agent, envs, temperature=0.5, max_total_steps=512,
    max_moves=128, device=torch.device('cpu'), circuit_overrides=None,
):
    N = len(envs)
    all_obs = []
    for i, env in enumerate(envs):
        env.max_steps = max_total_steps + 100
        all_obs.append(env.reset())
        if circuit_overrides is not None:
            env.circuit = circuit_overrides[i]

    alice_obs = torch.stack([torch.from_numpy(o['alice']) for o in all_obs]).float().to(device)
    bob_obs = torch.stack([torch.from_numpy(o['bob']) for o in all_obs]).float().to(device)

    traces = [EpisodeTrace(noop_pattern=envs[i].circuit.noop_pattern) for i in range(N)]

    alice_hidden = bob_hidden = alice_recv_msg = bob_recv_msg = None
    alice_prev_act = torch.zeros(N, dtype=torch.long, device=device)
    bob_prev_act = torch.zeros(N, dtype=torch.long, device=device)
    alive = np.ones(N, dtype=bool)
    move_counts = np.zeros(N, dtype=np.int32)

    for t in range(max_total_steps):
        if not alive.any():
            break

        obs_emb_a = agent._encode_obs(alice_obs)
        msg_in_a = alice_recv_msg if alice_recv_msg is not None else agent.msg_embedding(torch.zeros(N, dtype=torch.long, device=device))
        gru_in_a = torch.cat([obs_emb_a, msg_in_a, agent.action_embedding(alice_prev_act)], dim=-1).unsqueeze(1)
        if alice_hidden is None:
            alice_hidden = torch.zeros(agent.num_gru_layers, N, agent.hidden_dim, device=device)
        gru_out_a, alice_hidden = agent.gru(gru_in_a, alice_hidden)
        h_a = gru_out_a.squeeze(1)

        obs_emb_b = agent._encode_obs(bob_obs)
        msg_in_b = bob_recv_msg if bob_recv_msg is not None else agent.msg_embedding(torch.zeros(N, dtype=torch.long, device=device))
        gru_in_b = torch.cat([obs_emb_b, msg_in_b, agent.action_embedding(bob_prev_act)], dim=-1).unsqueeze(1)
        if bob_hidden is None:
            bob_hidden = torch.zeros(agent.num_gru_layers, N, agent.hidden_dim, device=device)
        gru_out_b, bob_hidden = agent.gru(gru_in_b, bob_hidden)
        h_b = gru_out_b.squeeze(1)

        a_g = F.gumbel_softmax(agent.msg_head(h_a), tau=temperature, hard=True, dim=-1)
        a_msg_soft = a_g @ agent.msg_embedding.weight[1:]
        a_msg_token = a_g.argmax(dim=-1)
        b_g = F.gumbel_softmax(agent.msg_head(h_b), tau=temperature, hard=True, dim=-1)
        b_msg_soft = b_g @ agent.msg_embedding.weight[1:]
        b_msg_token = b_g.argmax(dim=-1)

        a_act = agent.action_head(h_a).argmax(dim=-1)
        b_act = agent.action_head(h_b).argmax(dim=-1)

        a_msg_np, b_msg_np = a_msg_token.cpu().numpy(), b_msg_token.cpu().numpy()
        a_act_np, b_act_np = a_act.cpu().numpy(), b_act.cpu().numpy()

        for i in range(N):
            if alive[i]:
                traces[i].alice_messages.append(int(a_msg_np[i]))
                traces[i].bob_messages.append(int(b_msg_np[i]))
                traces[i].alice_actions.append(int(a_act_np[i]))
                traces[i].bob_actions.append(int(b_act_np[i]))

        new_a_obs, new_b_obs = [], []
        for i in range(N):
            if not alive[i]:
                new_a_obs.append(all_obs[i]['alice'])
                new_b_obs.append(all_obs[i]['bob'])
                continue
            obs_new, rew, terminated, info = envs[i].joint_step(int(a_act_np[i]), int(b_act_np[i]))
            if envs[i].circuit.lookup(int(a_act_np[i]), int(b_act_np[i])) != NOOP:
                move_counts[i] += 1
            traces[i].total_steps = t + 1
            if info['both_done']:
                traces[i].success = True
                alive[i] = False
            elif move_counts[i] >= max_moves:
                alive[i] = False
            traces[i].move_count = int(move_counts[i])
            all_obs[i] = obs_new
            new_a_obs.append(obs_new['alice'])
            new_b_obs.append(obs_new['bob'])

        alice_obs = torch.stack([torch.from_numpy(o) for o in new_a_obs]).float().to(device)
        bob_obs = torch.stack([torch.from_numpy(o) for o in new_b_obs]).float().to(device)
        alice_recv_msg, bob_recv_msg = b_msg_soft, a_msg_soft
        alice_prev_act, bob_prev_act = a_act + 1, b_act + 1

    return traces


# ── Robust statistics helpers ────────────────────────────────────

def _winsorize(arr, upper_pct=95):
    """Clip values above the upper_pct percentile."""
    if len(arr) == 0:
        return arr
    cap = np.percentile(arr, upper_pct)
    return np.clip(arr, None, cap)


def _robust_summary(arr):
    """Median, winsorized mean, IQR, p95."""
    arr = np.asarray(arr, dtype=float)
    if len(arr) == 0:
        return {'n': 0, 'median': 0, 'mean_w': 0, 'p25': 0, 'p75': 0, 'p95': 0, 'iqr': 0}
    w = _winsorize(arr)
    return {
        'n': len(arr),
        'median': float(np.median(arr)),
        'mean_w': float(np.mean(w)),
        'p25': float(np.percentile(arr, 25)),
        'p75': float(np.percentile(arr, 75)),
        'p95': float(np.percentile(arr, 95)),
        'iqr': float(np.percentile(arr, 75) - np.percentile(arr, 25)),
    }


def _count_outliers(arr, multiplier=2.0):
    """Count episodes longer than multiplier * median."""
    arr = np.asarray(arr, dtype=float)
    if len(arr) == 0:
        return 0
    return int(np.sum(arr > multiplier * np.median(arr)))


# ── Episode-level helpers ────────────────────────────────────────

def _shannon_entropy(counts):
    """Entropy in nats from a count array."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)))


def _episode_operators(tr, env):
    """Operator name (or NOOP) at each timestep."""
    return [env.circuit.lookup(a, b)
            for a, b in zip(tr.alice_actions, tr.bob_actions)]


def _episode_runs(tr, env):
    """Contiguous runs of the same operator: list of (operator, length)."""
    ops = _episode_operators(tr, env)
    runs = []
    prev, start = None, 0
    for t, op in enumerate(ops):
        if op != prev:
            if prev is not None:
                runs.append((prev, t - start))
            prev, start = op, t
    if prev is not None:
        runs.append((prev, len(ops) - start))
    return runs


def _episode_net_effective(tr, env):
    """(total_moves, net_effective_moves, per-step bool mask)."""
    ops = _episode_operators(tr, env)
    T = len(ops)
    net_eff = [False] * T
    runs, prev, start = [], None, 0
    for t in range(T):
        if ops[t] == NOOP:
            if prev is not None and prev != NOOP:
                runs.append((prev, start, t - start))
            prev, start = NOOP, t
        elif ops[t] != prev:
            if prev is not None and prev != NOOP:
                runs.append((prev, start, t - start))
            prev, start = ops[t], t
    if prev is not None and prev != NOOP:
        runs.append((prev, start, T - start))

    total, effective = 0, 0
    for op, s, length in runs:
        net_count = length % 4
        total += length
        effective += net_count
        for i in range(length - net_count, length):
            net_eff[s + i] = True
    return total, effective, net_eff


# ── Analysis: search-by-elimination strategy ─────────────────────

def analyze_identity_cycling(traces, envs):
    """Quantify the identity-cycling search strategy.

    Agents run each candidate operator exactly 4 times (period = identity),
    observe the result, then move on.  Only the final partial run is productive.
    """
    run_length_counts = Counter()
    identity_rate_per_ep = []    # fraction of move runs that are exactly length 4
    net_eff_per_ep = []          # net-effective moves per episode
    unique_ops_per_ep = []       # distinct operators attempted
    identity_cycles_per_ep = []  # count of length-4 runs
    all_fours_except_last = 0    # episodes with perfect cycling pattern

    for tr, env in zip(traces, envs):
        runs = _episode_runs(tr, env)
        move_runs = [(op, n) for op, n in runs if op != NOOP]
        if not move_runs:
            continue

        for op, n in move_runs:
            run_length_counts[n] += 1

        n_identity = sum(1 for _, n in move_runs if n == 4)
        identity_cycles_per_ep.append(n_identity)
        identity_rate_per_ep.append(n_identity / len(move_runs) if move_runs else 0)

        _, net_eff, _ = _episode_net_effective(tr, env)
        net_eff_per_ep.append(net_eff)

        ops_used = set(op for op, _ in move_runs)
        unique_ops_per_ep.append(len(ops_used))

        if len(move_runs) > 1 and all(n == 4 for _, n in move_runs[:-1]):
            all_fours_except_last += 1

    # Correlation between identity cycles and unique operators
    if len(identity_cycles_per_ep) > 5:
        corr = float(np.corrcoef(identity_cycles_per_ep, unique_ops_per_ep)[0, 1])
    else:
        corr = 0.0

    return {
        'run_length_distribution': dict(sorted(run_length_counts.items())),
        'identity_rate': _robust_summary(identity_rate_per_ep),
        'net_effective_moves': _robust_summary(net_eff_per_ep),
        'unique_operators_tried': _robust_summary(unique_ops_per_ep),
        'identity_cycles': _robust_summary(identity_cycles_per_ep),
        'perfect_cycling_episodes': all_fours_except_last,
        'perfect_cycling_pct': all_fours_except_last / max(len(traces), 1) * 100,
        'corr_cycles_vs_unique_ops': corr,
    }


# ── Analysis: noop as phase separator ────────────────────────────

def analyze_noop_phases(traces, envs):
    """Characterize noop phases as transition markers between search and commit.

    Finding: noop phases occur at most once per episode, always between the
    search phase (identity cycles) and the commit phase (productive moves).
    """
    n_with_noop = 0
    n_without_noop = 0
    noop_before_productive = 0  # noop followed by net-effective moves
    identity_before_noop = []   # identity cycles before the noop
    identity_after_noop = []    # identity cycles after the noop
    noop_lengths = []

    for tr, env in zip(traces, envs):
        runs = _episode_runs(tr, env)
        noop_idx = None
        for i, (op, n) in enumerate(runs):
            if op == NOOP:
                noop_idx = i
                noop_lengths.append(n)
                break

        if noop_idx is None:
            n_without_noop += 1
            continue

        n_with_noop += 1

        # Remaining net-effective moves after noop?
        remaining_moves = [(o, n) for o, n in runs[noop_idx + 1:] if o != NOOP]
        remaining_net = sum(n % 4 for _, n in remaining_moves)
        if remaining_net > 0:
            noop_before_productive += 1

        before = sum(1 for o, n in runs[:noop_idx] if o != NOOP and n == 4)
        after = sum(1 for o, n in runs[noop_idx + 1:] if o != NOOP and n == 4)
        identity_before_noop.append(before)
        identity_after_noop.append(after)

    return {
        'episodes_with_noop': n_with_noop,
        'episodes_without_noop': n_without_noop,
        'noop_before_productive_pct': noop_before_productive / max(n_with_noop, 1) * 100,
        'noop_length': _robust_summary(noop_lengths) if noop_lengths else {},
        'identity_cycles_before_noop': _robust_summary(identity_before_noop) if identity_before_noop else {},
        'identity_cycles_after_noop': _robust_summary(identity_after_noop) if identity_after_noop else {},
    }


def build_operator_message_table(traces, envs, vocab_size):
    """Operator x message count matrices for heatmap plotting."""
    op_alice = defaultdict(lambda: np.zeros(vocab_size))
    op_bob = defaultdict(lambda: np.zeros(vocab_size))
    for tr, env in zip(traces, envs):
        ops = _episode_operators(tr, env)
        for t, op in enumerate(ops):
            if op != NOOP:
                op_alice[op][tr.alice_messages[t]] += 1
                op_bob[op][tr.bob_messages[t]] += 1
    return dict(op_alice), dict(op_bob)


# ── Main analysis orchestrator ───────────────────────────────────

def run_analysis(traces, envs, vocab_size):
    """Run all analyses on anti-diagonal successful episodes."""
    n = len(traces)
    steps = np.array([tr.total_steps for tr in traces])
    moves = np.array([tr.move_count for tr in traces])

    return {
        'n_episodes': n,
        'task': {
            'steps': _robust_summary(steps),
            'moves': _robust_summary(moves),
            'n_outliers_2x_median': _count_outliers(steps),
        },
        'identity_cycling': analyze_identity_cycling(traces, envs),
        'noop_phases': analyze_noop_phases(traces, envs),
    }


# ── Reporting ────────────────────────────────────────────────────

def _fmt(s):
    """Format a robust summary compactly."""
    return f"median={s['median']:.1f}  mean*={s['mean_w']:.1f}  IQR=[{s['p25']:.1f}, {s['p75']:.1f}]  p95={s['p95']:.1f}"


def print_report(results):
    r = results
    t = r['task']
    ic = r['identity_cycling']
    np_ = r['noop_phases']

    print(f"\n{'='*68}")
    print(f"  ANTI-DIAGONAL SUCCESS  (n={r['n_episodes']})")
    print(f"{'='*68}")

    print(f"\n  Task (winsorized at p95):")
    print(f"    Steps:    {_fmt(t['steps'])}")
    print(f"    Moves:    {_fmt(t['moves'])}")
    print(f"    Outliers (>2x median steps): {t['n_outliers_2x_median']}")

    print(f"\n  Search-by-elimination strategy:")
    print(f"    Run length distribution: {ic['run_length_distribution']}")
    print(f"    Identity cycling rate (runs=4 / total runs): {_fmt(ic['identity_rate'])}")
    print(f"    Perfect cycling (all runs=4 except last): "
          f"{ic['perfect_cycling_episodes']}/{r['n_episodes']} "
          f"({ic['perfect_cycling_pct']:.0f}%)")
    print(f"    Net-effective moves/episode: {_fmt(ic['net_effective_moves'])}")
    print(f"    Unique operators tried:      {_fmt(ic['unique_operators_tried'])}")
    print(f"    Identity cycles/episode:     {_fmt(ic['identity_cycles'])}")
    print(f"    Corr(identity_cycles, unique_ops): {ic['corr_cycles_vs_unique_ops']:.3f}")

    print(f"\n  Noop as phase separator:")
    print(f"    Episodes with noop: {np_['episodes_with_noop']}  "
          f"without: {np_['episodes_without_noop']}")
    if np_['episodes_with_noop'] > 0:
        print(f"    Noop followed by productive moves: "
              f"{np_['noop_before_productive_pct']:.0f}%")
        if np_['noop_length']:
            print(f"    Noop length: {_fmt(np_['noop_length'])}")
        if np_['identity_cycles_before_noop']:
            print(f"    Identity cycles before noop: "
                  f"{_fmt(np_['identity_cycles_before_noop'])}")
            print(f"    Identity cycles after noop:  "
                  f"{_fmt(np_['identity_cycles_after_noop'])}")


# ── Plots ────────────────────────────────────────────────────────

def plot_episode_traces(main_tr, main_env, anti_tr, anti_env, vocab_size, save_path):
    """Two representative episodes: main_diag (top) and anti_diag (bottom)."""
    fig, axes = plt.subplots(2, 1, figsize=(16, 8), sharex=False)

    for ax, tr, env, label in [
        (axes[0], main_tr, main_env, 'main_diag'),
        (axes[1], anti_tr, anti_env, 'anti_diag'),
    ]:
        circuit = env.circuit
        T = len(tr.alice_actions)
        ts = np.arange(T)
        _, _, net_effective = _episode_net_effective(tr, env)
        n_net = sum(net_effective)

        for t in range(T):
            op = circuit.lookup(tr.alice_actions[t], tr.bob_actions[t])
            if op == NOOP:
                color = '#ffd4d4'
            elif net_effective[t]:
                color = '#8fca8f'
            else:
                color = '#d4f0d4'
            ax.axvspan(t - 0.5, t + 0.5, color=color, alpha=0.7, linewidth=0)

        ax.plot(ts, tr.alice_messages[:T], 'o-', color='#4C72B0',
                markersize=4, linewidth=0.8, alpha=0.7, zorder=3, label='Alice msg')
        ax.plot(ts, tr.bob_messages[:T], 'x-', color='#DD8452',
                markersize=4, linewidth=0.8, alpha=0.7, zorder=3, label='Bob msg')

        prev_pair, pair_start = None, 0
        for t in range(T + 1):
            pair = (tr.alice_actions[t], tr.bob_actions[t]) if t < T else None
            if pair != prev_pair:
                if prev_pair is not None:
                    mid = (pair_start + t - 1) / 2
                    run_len = t - pair_start
                    op = circuit.lookup(prev_pair[0], prev_pair[1])
                    op_str = 'noop' if op == NOOP else op
                    net_in_run = sum(net_effective[pair_start:t])
                    if run_len >= 2:
                        extra = f' ({net_in_run}net)' if op != NOOP else ''
                        ax.text(mid, vocab_size + 4, f'{op_str}{extra}',
                                ha='center', va='bottom', fontsize=6.5,
                                color='#333333', weight='bold')
                    elif run_len == 1 and op != NOOP:
                        ax.text(mid, vocab_size + 4, f'{op_str}',
                                ha='center', va='bottom', fontsize=5.5,
                                color='#666666', rotation=45)
                pair_start = t
                prev_pair = pair
            if t > 0 and t < T and pair != (tr.alice_actions[t - 1], tr.bob_actions[t - 1]):
                ax.axvline(t - 0.5, color='#888888', linewidth=0.6, alpha=0.4, linestyle=':')

        n_noop = sum(1 for a, b in zip(tr.alice_actions, tr.bob_actions) if circuit.lookup(a, b) == NOOP)
        n_move = T - n_noop
        ax.set_ylabel('Message token ID', fontsize=9)
        ax.set_ylim(-5, vocab_size + 22)
        ax.set_xlim(-0.5, T - 0.5)
        ax.set_title(f'{label}  |  {T} steps: {n_noop} noop, '
                     f'{n_move} move ({n_net} net-effective)  |  '
                     f'dark green = net move,  light green = identity cycle,  '
                     f'red = noop', fontsize=9)
        ax.legend(loc='lower right', fontsize=8, framealpha=0.9)

    axes[1].set_xlabel('Timestep', fontsize=9)
    fig.suptitle('Representative episode traces', fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=180)
    plt.close(fig)


def plot_operator_message_heatmap(traces, envs, vocab_size, save_path):
    """Heatmap: P(token | operator) for each agent."""
    op_alice, op_bob = build_operator_message_table(traces, envs, vocab_size)
    if not op_alice:
        return

    ops = sorted(op_alice.keys())
    used_tokens = set()
    for counts in list(op_alice.values()) + list(op_bob.values()):
        used_tokens.update(np.where(counts > 0)[0])
    if not used_tokens:
        return
    tokens = sorted(used_tokens)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, max(4, len(ops) * 0.6)))
    for ax, op_table, agent in [(ax1, op_alice, 'Alice'), (ax2, op_bob, 'Bob')]:
        mat = np.zeros((len(ops), len(tokens)))
        for i, op in enumerate(ops):
            row = op_table[op][tokens]
            total = row.sum()
            if total > 0:
                mat[i] = row / total
        im = ax.imshow(mat, aspect='auto', cmap='Blues', interpolation='nearest')
        ax.set_yticks(range(len(ops)))
        ax.set_yticklabels(ops, fontsize=8)
        if len(tokens) > 30:
            step = len(tokens) // 20
            ax.set_xticks(range(0, len(tokens), step))
            ax.set_xticklabels([tokens[i] for i in range(0, len(tokens), step)], fontsize=7)
        else:
            ax.set_xticks(range(len(tokens)))
            ax.set_xticklabels(tokens, fontsize=7)
        ax.set_xlabel('Message token')
        ax.set_ylabel('Operator')
        ax.set_title(f'{agent}: P(token | operator)')
        fig.colorbar(im, ax=ax, shrink=0.8)

    fig.suptitle('Operator-message contingency', fontsize=13)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_step_distribution(traces, save_path):
    """Histogram of episode lengths with percentile markers."""
    steps = [tr.total_steps for tr in traces]
    if not steps:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(steps, bins=50, color='#4C72B0', alpha=0.7, edgecolor='white')
    for pct, color, ls in [(50, '#333', '-'), (75, '#888', '--'), (95, '#cc4444', ':')]:
        val = np.percentile(steps, pct)
        ax.axvline(val, color=color, linestyle=ls, linewidth=1.5, label=f'p{pct}={val:.0f}')
    ax.set_xlabel('Episode length (steps)')
    ax.set_ylabel('Count')
    ax.set_title(f'Episode length distribution (n={len(steps)})')
    ax.legend()
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_run_length_distribution(ic_results, save_path):
    """Bar chart of operator run lengths, highlighting the period-4 identity peak."""
    dist = ic_results['run_length_distribution']
    if not dist:
        return
    lengths = sorted(dist.keys())
    counts = [dist[l] for l in lengths]

    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ['#8fca8f' if l == 4 else '#4C72B0' for l in lengths]
    ax.bar([str(l) for l in lengths], counts, color=colors, edgecolor='white')
    ax.set_xlabel('Operator run length')
    ax.set_ylabel('Count')
    ax.set_title('Operator run length distribution (green = identity cycle, period 4)')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ── Helpers ──────────────────────────────────────────────────────

def get_device(requested='auto'):
    if requested != 'auto':
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def load_agent(checkpoint_path, device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = ckpt['config']
    agent = SharedAgent(
        vocab_size=config['vocab_size'], emb_dim=config['emb_dim'],
        hidden_dim=config['hidden_dim'],
        num_encoder_layers=config.get('num_encoder_layers', 2),
        num_gru_layers=config.get('num_gru_layers', 1),
    )
    agent.load_state_dict(ckpt['agent_state_dict'])
    agent = agent.to(device)
    agent.eval()
    return agent, config, ckpt.get('iteration', '?')


def _pick_representative(trs, envz, prefer_leading_noop=False):
    if not trs:
        return None, None
    lengths = [len(tr.alice_actions) for tr in trs]
    med = int(np.median(lengths))
    best_i, best_score = 0, float('inf')
    for i, tr in enumerate(trs):
        if tr.move_count < 4:
            continue
        score = abs(lengths[i] - med)
        if prefer_leading_noop:
            first_op = envz[i].circuit.lookup(tr.alice_actions[0], tr.bob_actions[0])
            if first_op == NOOP:
                score -= 10
        if score < best_score:
            best_i, best_score = i, score
    return trs[best_i], envz[best_i]


def _print_episode_trace(tr, env, ep_idx):
    circuit = env.circuit
    print(f"\n{'~'*72}")
    print(f"  EPISODE {ep_idx}  |  steps={len(tr.alice_actions)}  "
          f"moves={tr.move_count}  noop_pattern={tr.noop_pattern}")
    print(f"{'~'*72}")
    print(f"  Circuit table (Alice rows, Bob cols):")
    print(f"  {'':8s}  B=0        B=1        B=2        B=3")
    for a in range(4):
        row = [f"{'---' if circuit.lookup(a, b) == NOOP else circuit.lookup(a, b):10s}" for b in range(4)]
        print(f"  A={a}    {''.join(row)}")
    print(f"\n  {'t':>3s}  {'phase':6s}  {'A_act':5s} {'B_act':5s}  "
          f"{'operator':10s}  {'A_msg':>5s} {'B_msg':>5s}  notes")
    print(f"  {'~'*68}")
    prev_a, prev_b = None, None
    for t in range(len(tr.alice_actions)):
        a_act, b_act = tr.alice_actions[t], tr.bob_actions[t]
        a_msg, b_msg = tr.alice_messages[t], tr.bob_messages[t]
        op = circuit.lookup(a_act, b_act)
        is_noop = (op == NOOP)
        notes = []
        if t == 0:
            notes.append("start")
        elif is_noop != (circuit.lookup(tr.alice_actions[t - 1], tr.bob_actions[t - 1]) == NOOP):
            notes.append(f"<< {'noop' if is_noop else 'MOVE'}")
        if prev_a is not None and a_msg != prev_a:
            notes.append(f"A:{prev_a}->{a_msg}")
        if prev_b is not None and b_msg != prev_b:
            notes.append(f"B:{prev_b}->{b_msg}")
        phase = 'noop' if is_noop else 'MOVE'
        op_disp = '---' if is_noop else op
        print(f"  {t:3d}  {phase:6s}  A={a_act:1d}   B={b_act:1d}    "
              f"{op_disp:10s}  {a_msg:5d} {b_msg:5d}  {'  '.join(notes)}")
        prev_a, prev_b = a_msg, b_msg


# ── Main ─────────────────────────────────────────────────────────

def evaluate(
    checkpoint_path, episodes=256, max_total_steps=512, max_moves=128,
    temperature=0.5, scramble_depth=2, goal_depth=1, seed=42, device='auto',
):
    device = get_device(device)
    agent, config, iteration = load_agent(checkpoint_path, device)
    vocab_size = config['vocab_size']

    print(f"Loaded checkpoint: iteration {iteration}")
    print(f"Config: {config}")
    print(f"Device: {device}")
    print(f"Eval: {episodes} episodes, scramble={scramble_depth}, "
          f"goal={goal_depth}, max_steps={max_total_steps}, max_moves={max_moves}\n")

    circuit_sampler = CircuitSampler(seed=seed)
    circuits = [circuit_sampler.val_random() for _ in range(episodes)]
    envs = [CubeEnv(scramble_depth=scramble_depth, goal_depth=goal_depth,
                     max_steps=9999, seed=seed + 2_000_000 + i)
            for i in range(episodes)]

    print("Running eval episodes...")
    with torch.no_grad():
        traces = play_batch_eval_detailed(
            agent, envs, temperature, max_total_steps, max_moves, device,
            circuit_overrides=circuits)

    ckpt_dir = str(Path(checkpoint_path).parent)

    # Re-create envs for analysis (rollout mutated them)
    envs_a = [CubeEnv(scramble_depth=scramble_depth, goal_depth=goal_depth,
                       max_steps=9999, seed=seed + 2_000_000 + i)
              for i in range(episodes)]
    for e, c in zip(envs_a, circuits):
        e.reset()
        e.circuit = c

    # ── Split: anti-diag success is the focus ────────────────────
    n_total = len(traces)
    failed = [tr for tr in traces if not tr.success]
    fail_main = sum(1 for tr in failed if tr.noop_pattern == 'main_diag')
    fail_anti = sum(1 for tr in failed if tr.noop_pattern == 'anti_diag')
    n_success = n_total - len(failed)

    anti_idx = [i for i, tr in enumerate(traces) if tr.success and tr.noop_pattern == 'anti_diag']
    anti_traces = [traces[i] for i in anti_idx]
    anti_envs = [envs_a[i] for i in anti_idx]

    main_idx = [i for i, tr in enumerate(traces) if tr.success and tr.noop_pattern == 'main_diag']
    main_traces = [traces[i] for i in main_idx]
    main_envs = [envs_a[i] for i in main_idx]

    # ── Overall ──────────────────────────────────────────────────
    print(f"\nOverall: {n_success}/{n_total} ({n_success / n_total * 100:.1f}%)")
    print(f"  Failed: {len(failed)} (main_diag={fail_main}, anti_diag={fail_anti})")
    print(f"  Success: main_diag={len(main_traces)} (weight-sharing artefact, excluded), "
          f"anti_diag={len(anti_traces)}")

    # ── Anti-diagonal analysis ───────────────────────────────────
    anti_results = {}
    if anti_traces:
        anti_results = run_analysis(anti_traces, anti_envs, vocab_size)
        print_report(anti_results)

    # ── Plots ────────────────────────────────────────────────────
    if main_traces and anti_traces:
        repr_main_tr, repr_main_env = _pick_representative(main_traces, main_envs, prefer_leading_noop=True)
        repr_anti_tr, repr_anti_env = _pick_representative(anti_traces, anti_envs)
        plot_episode_traces(repr_main_tr, repr_main_env, repr_anti_tr, repr_anti_env,
                            vocab_size, os.path.join(ckpt_dir, 'episode_traces.png'))
        print(f"\n  Saved: episode_traces.png")

    if anti_traces:
        plot_operator_message_heatmap(anti_traces, anti_envs, vocab_size,
                                      os.path.join(ckpt_dir, 'operator_message_heatmap.png'))
        print(f"  Saved: operator_message_heatmap.png")

        plot_step_distribution(anti_traces, os.path.join(ckpt_dir, 'step_distribution.png'))
        print(f"  Saved: step_distribution.png")

        plot_run_length_distribution(anti_results['identity_cycling'],
                                     os.path.join(ckpt_dir, 'run_length_distribution.png'))
        print(f"  Saved: run_length_distribution.png")

    # ── Example trace ────────────────────────────────────────────
    if anti_traces:
        for i, (tr, env) in enumerate(zip(anti_traces, anti_envs)):
            has_noop = any(env.circuit.lookup(a, b) == NOOP
                          for a, b in zip(tr.alice_actions, tr.bob_actions))
            if has_noop and tr.move_count > 5:
                print(f"\n  Example anti-diagonal episode:")
                _print_episode_trace(tr, env, i)
                break

    # ── Save JSON ────────────────────────────────────────────────
    json_results = {
        'overall': {
            'n_episodes': n_total, 'success_rate': n_success / n_total,
            'n_success': n_success, 'n_failed': len(failed),
            'failed_main_diag': fail_main, 'failed_anti_diag': fail_anti,
            'success_main_diag': len(main_traces), 'success_anti_diag': len(anti_traces),
        },
        'anti_diag_success': anti_results,
        'meta': {
            'checkpoint': checkpoint_path, 'iteration': iteration,
            'episodes': episodes, 'scramble_depth': scramble_depth,
            'goal_depth': goal_depth, 'seed': seed, 'config': config,
        },
    }
    json_path = os.path.join(ckpt_dir, 'eval_results.json')
    with open(json_path, 'w') as f:
        json.dump(json_results, f, indent=2, default=str)
    print(f"\nResults saved to {json_path}")
    return json_results


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint_path', type=str, required=True)
    p.add_argument('--episodes', type=int, default=256)
    p.add_argument('--max_total_steps', type=int, default=512)
    p.add_argument('--max_moves', type=int, default=128)
    p.add_argument('--temperature', type=float, default=0.5)
    p.add_argument('--scramble_depth', type=int, default=2)
    p.add_argument('--goal_depth', type=int, default=1)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', type=str, default='auto')
    args = p.parse_args()
    evaluate(**vars(args))


if __name__ == '__main__':
    main()
