"""Batched episode rollout for the emergent language cube game.

All N episodes run in lockstep — one batched GRU forward pass per step
instead of N sequential single-episode passes. The env stepping is still
Python loops (unavoidable), but the neural net work is fully batched for
GPU utilization.
"""

import torch
import numpy as np
from dataclasses import dataclass

from cube_env import CubeEnv, NOOP


@dataclass
class BatchResult:
    """Batched episode results with per-episode accumulated tensors."""
    # Per-episode (N,) — accumulated over alive timesteps, have gradients
    alice_sum_act_lp: torch.Tensor
    alice_sum_act_ent: torch.Tensor
    alice_sum_msg_ent: torch.Tensor
    bob_sum_act_lp: torch.Tensor
    bob_sum_act_ent: torch.Tensor
    bob_sum_msg_ent: torch.Tensor
    episode_lengths: torch.Tensor  # (N,) float — alive steps per episode

    # Per-episode scalars (no grad, for GRPO / logging)
    rewards: np.ndarray       # (N,)
    successes: np.ndarray     # (N,) bool
    move_counts: np.ndarray   # (N,)
    total_steps: np.ndarray   # (N,)


def play_batch(
    agent,
    envs: list[CubeEnv],
    temperature: float = 1.0,
    max_total_steps: int = 256,
    max_moves: int = 64,
    device: torch.device = torch.device('cpu'),
) -> BatchResult:
    """Roll out N episodes in parallel with batched agent inference.

    Args:
        agent: SharedAgent (used for both Alice and Bob).
        envs: list of N CubeEnv instances (reset() called on each).
        temperature: Gumbel-Softmax temperature.
        max_total_steps: hard cap on total timesteps per episode.
        max_moves: budget for actual cube operations per episode.
        device: torch device for agent computation.

    Returns:
        BatchResult with per-episode accumulated log-probs and entropies.
    """
    N = len(envs)

    # Reset all envs and stack observations
    all_obs = []
    for env in envs:
        env.max_steps = max_total_steps + 100
        all_obs.append(env.reset())

    alice_obs = torch.stack(
        [torch.from_numpy(o['alice']) for o in all_obs]
    ).float().to(device)  # (N, 3, 2, 2, 2)
    bob_obs = torch.stack(
        [torch.from_numpy(o['bob']) for o in all_obs]
    ).float().to(device)

    # Hidden states — None triggers zero init in agent
    alice_hidden = None
    bob_hidden = None

    # Sentinel inputs for t=0
    alice_recv_msg = None
    bob_recv_msg = None
    alice_prev_act = torch.zeros(N, dtype=torch.long, device=device)
    bob_prev_act = torch.zeros(N, dtype=torch.long, device=device)

    # Accumulators (will build computation graph through += ops)
    alice_sum_act_lp = torch.zeros(N, device=device)
    alice_sum_act_ent = torch.zeros(N, device=device)
    alice_sum_msg_ent = torch.zeros(N, device=device)
    bob_sum_act_lp = torch.zeros(N, device=device)
    bob_sum_act_ent = torch.zeros(N, device=device)
    bob_sum_msg_ent = torch.zeros(N, device=device)
    episode_lengths = torch.zeros(N, device=device)

    # Tracking (CPU, no grad)
    alive = np.ones(N, dtype=bool)
    rewards = np.zeros(N, dtype=np.float32)
    successes = np.zeros(N, dtype=bool)
    move_counts = np.zeros(N, dtype=np.int32)
    total_steps = np.zeros(N, dtype=np.int32)

    for t in range(max_total_steps):
        if not alive.any():
            break

        alive_t = torch.from_numpy(alive.astype(np.float32)).to(device)  # (N,)

        # Batched forward: both agents in one call each
        a_msg, a_act, a_lp, a_ae, a_me, a_h = agent(
            alice_obs, alice_recv_msg, alice_prev_act, alice_hidden, temperature
        )
        b_msg, b_act, b_lp, b_ae, b_me, b_h = agent(
            bob_obs, bob_recv_msg, bob_prev_act, bob_hidden, temperature
        )

        # Accumulate only for alive episodes
        alice_sum_act_lp = alice_sum_act_lp + a_lp * alive_t
        alice_sum_act_ent = alice_sum_act_ent + a_ae * alive_t
        alice_sum_msg_ent = alice_sum_msg_ent + a_me * alive_t
        bob_sum_act_lp = bob_sum_act_lp + b_lp * alive_t
        bob_sum_act_ent = bob_sum_act_ent + b_ae * alive_t
        bob_sum_msg_ent = bob_sum_msg_ent + b_me * alive_t
        episode_lengths = episode_lengths + alive_t

        # Step envs (CPU loop — fast, just numpy shuffling)
        a_acts_np = a_act.detach().cpu().numpy()
        b_acts_np = b_act.detach().cpu().numpy()
        new_a_obs = []
        new_b_obs = []

        for i in range(N):
            if not alive[i]:
                # Stale obs — will be masked out anyway
                new_a_obs.append(all_obs[i]['alice'])
                new_b_obs.append(all_obs[i]['bob'])
                continue

            obs_new, rew, terminated, info = envs[i].joint_step(
                int(a_acts_np[i]), int(b_acts_np[i])
            )

            op_name = envs[i].circuit.lookup(int(a_acts_np[i]), int(b_acts_np[i]))
            if op_name != NOOP:
                move_counts[i] += 1
            total_steps[i] = t + 1

            if info['both_done']:
                rewards[i] = rew
                successes[i] = True
                alive[i] = False
            elif move_counts[i] >= max_moves:
                alive[i] = False

            all_obs[i] = obs_new  # cache for stale-obs fallback
            new_a_obs.append(obs_new['alice'])
            new_b_obs.append(obs_new['bob'])

        # Stack new observations
        alice_obs = torch.stack(
            [torch.from_numpy(o) for o in new_a_obs]
        ).float().to(device)
        bob_obs = torch.stack(
            [torch.from_numpy(o) for o in new_b_obs]
        ).float().to(device)

        # Cross-deliver messages (NO detach — gradients must flow)
        alice_recv_msg = b_msg
        bob_recv_msg = a_msg
        alice_prev_act = (a_act + 1).detach()
        bob_prev_act = (b_act + 1).detach()
        alice_hidden = a_h
        bob_hidden = b_h

    return BatchResult(
        alice_sum_act_lp=alice_sum_act_lp,
        alice_sum_act_ent=alice_sum_act_ent,
        alice_sum_msg_ent=alice_sum_msg_ent,
        bob_sum_act_lp=bob_sum_act_lp,
        bob_sum_act_ent=bob_sum_act_ent,
        bob_sum_msg_ent=bob_sum_msg_ent,
        episode_lengths=episode_lengths,
        rewards=rewards,
        successes=successes,
        move_counts=move_counts,
        total_steps=total_steps,
    )


def play_batch_eval(
    agent,
    envs: list[CubeEnv],
    temperature: float = 0.5,
    max_total_steps: int = 256,
    max_moves: int = 64,
    device: torch.device = torch.device('cpu'),
) -> dict:
    """Batched eval rollout with greedy actions (no gradients)."""
    N = len(envs)

    all_obs = []
    for env in envs:
        env.max_steps = max_total_steps + 100
        all_obs.append(env.reset())

    alice_obs = torch.stack(
        [torch.from_numpy(o['alice']) for o in all_obs]
    ).float().to(device)
    bob_obs = torch.stack(
        [torch.from_numpy(o['bob']) for o in all_obs]
    ).float().to(device)

    alice_hidden = None
    bob_hidden = None
    alice_recv_msg = None
    bob_recv_msg = None
    alice_prev_act = torch.zeros(N, dtype=torch.long, device=device)
    bob_prev_act = torch.zeros(N, dtype=torch.long, device=device)

    alive = np.ones(N, dtype=bool)
    successes = np.zeros(N, dtype=bool)
    move_counts = np.zeros(N, dtype=np.int32)
    total_steps = np.zeros(N, dtype=np.int32)

    for t in range(max_total_steps):
        if not alive.any():
            break

        a_msg, a_act, a_h = agent.act_greedy(
            alice_obs, alice_recv_msg, alice_prev_act, alice_hidden, temperature
        )
        b_msg, b_act, b_h = agent.act_greedy(
            bob_obs, bob_recv_msg, bob_prev_act, bob_hidden, temperature
        )

        a_acts_np = a_act.cpu().numpy()
        b_acts_np = b_act.cpu().numpy()
        new_a_obs = []
        new_b_obs = []

        for i in range(N):
            if not alive[i]:
                new_a_obs.append(all_obs[i]['alice'])
                new_b_obs.append(all_obs[i]['bob'])
                continue

            obs_new, rew, terminated, info = envs[i].joint_step(
                int(a_acts_np[i]), int(b_acts_np[i])
            )

            op_name = envs[i].circuit.lookup(int(a_acts_np[i]), int(b_acts_np[i]))
            if op_name != NOOP:
                move_counts[i] += 1
            total_steps[i] = t + 1

            if info['both_done']:
                successes[i] = True
                alive[i] = False
            elif move_counts[i] >= max_moves:
                alive[i] = False

            all_obs[i] = obs_new
            new_a_obs.append(obs_new['alice'])
            new_b_obs.append(obs_new['bob'])

        alice_obs = torch.stack(
            [torch.from_numpy(o) for o in new_a_obs]
        ).float().to(device)
        bob_obs = torch.stack(
            [torch.from_numpy(o) for o in new_b_obs]
        ).float().to(device)

        alice_recv_msg = b_msg
        bob_recv_msg = a_msg
        alice_prev_act = a_act + 1
        bob_prev_act = b_act + 1
        alice_hidden = a_h
        bob_hidden = b_h

    return {
        'successes': successes,
        'move_counts': move_counts,
        'total_steps': total_steps,
    }
