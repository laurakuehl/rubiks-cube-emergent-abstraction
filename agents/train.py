"""Training loop: Gumbel-Softmax messages + GRPO actions (batched).

Uses Group Relative Policy Optimization with batched rollouts for GPU
utilization. All episodes in a batch share a single forward pass per step.

Usage:
    python -m agents.train
    python -m agents.train --vocab_size 64 --episodes_per_batch 32 --num_iterations 10000
"""

import argparse
import os
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm

from cube_env import CubeEnv, CircuitSampler
from .agent import SharedAgent
from .game import play_batch, play_batch_eval, BatchResult


def get_device(requested='auto'):
    """Pick best available device: cuda > mps > cpu."""
    if requested != 'auto':
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')


def compute_grpo_loss(
    batch: BatchResult,
    action_entropy_coeff: float = 0.01,
    msg_entropy_coeff: float = 0.005,
) -> torch.Tensor:
    """GRPO loss over a batched rollout.

    Advantages are normalized within the batch. The per-episode sums of
    log-probs and entropies are already accumulated in BatchResult.
    """
    rewards = torch.from_numpy(batch.rewards).to(batch.alice_sum_act_lp.device)
    std_r = rewards.std()
    if std_r < 1e-8:
        advantages = torch.zeros_like(rewards)
    else:
        advantages = (rewards - rewards.mean()) / std_r

    # Avoid divide-by-zero for episodes that somehow have 0 length
    T = batch.episode_lengths.clamp(min=1)

    loss = torch.tensor(0.0, device=rewards.device)
    for sum_lp, sum_ae, sum_me in [
        (batch.alice_sum_act_lp, batch.alice_sum_act_ent, batch.alice_sum_msg_ent),
        (batch.bob_sum_act_lp, batch.bob_sum_act_ent, batch.bob_sum_msg_ent),
    ]:
        # REINFORCE: -advantage * mean_log_prob_per_step
        reinforce = -(advantages * sum_lp / T).mean()
        # Entropy bonuses (maximize → subtract from loss)
        act_ent = -(action_entropy_coeff * sum_ae / T).mean()
        msg_ent = -(msg_entropy_coeff * sum_me / T).mean()
        loss = loss + reinforce + act_ent + msg_ent

    return loss / 2  # average over 2 agents


def get_temperature(iteration, num_iterations, temp_start=2.0, temp_end=0.5, anneal_frac=0.5):
    """Linear temperature annealing."""
    progress = iteration / max(num_iterations, 1)
    if progress < anneal_frac:
        return temp_start + (temp_end - temp_start) * (progress / anneal_frac)
    return temp_end


def train(
    # Environment
    scramble_depth=5,
    goal_depth=3,
    seed=0,
    # Agent
    vocab_size=128,
    emb_dim=64,
    hidden_dim=128,
    num_encoder_layers=2,
    num_gru_layers=1,
    # Training
    num_iterations=50_000,
    episodes_per_batch=64,
    lr=3e-4,
    grad_clip=1.0,
    # Temperature
    temp_start=2.0,
    temp_end=0.5,
    temp_anneal_frac=0.5,
    # Entropy
    action_entropy_coeff=0.01,
    msg_entropy_coeff=0.005,
    # Episode
    max_total_steps=256,
    max_moves=64,
    # Logging
    eval_every=1000,
    eval_episodes=64,
    save_every=5000,
    save_dir='checkpoints',
    # Device
    device='auto',
):
    device = get_device(device)

    agent = SharedAgent(
        vocab_size=vocab_size,
        emb_dim=emb_dim,
        hidden_dim=hidden_dim,
        num_encoder_layers=num_encoder_layers,
        num_gru_layers=num_gru_layers,
    ).to(device)

    optimizer = torch.optim.Adam(agent.parameters(), lr=lr)
    circuit_sampler = CircuitSampler(seed=seed)

    # Pre-create env pools (reused every iteration via reset)
    train_envs = [
        CubeEnv(
            scramble_depth=scramble_depth,
            goal_depth=goal_depth,
            max_steps=9999,
            circuit_sampler=circuit_sampler,
            val_mode=False,
            seed=seed + i,
        )
        for i in range(episodes_per_batch)
    ]
    val_envs = [
        CubeEnv(
            scramble_depth=scramble_depth,
            goal_depth=goal_depth,
            max_steps=9999,
            circuit_sampler=circuit_sampler,
            val_mode=True,
            seed=seed + 1_000_000 + i,
        )
        for i in range(eval_episodes)
    ]

    best_eval_success = 0.0
    param_count = sum(p.numel() for p in agent.parameters())

    print(f"SharedAgent: {param_count:,} params | {device}")
    print(f"  iters={num_iterations}  batch={episodes_per_batch}  "
          f"moves={max_moves}  steps={max_total_steps}")
    print(f"  vocab={vocab_size}  emb={emb_dim}  hid={hidden_dim}  "
          f"enc_layers={num_encoder_layers}  gru_layers={num_gru_layers}")
    print(f"  lr={lr}  temp={temp_start}->{temp_end}")
    print()

    pbar = tqdm(range(num_iterations), desc="train", unit="it", dynamic_ncols=True)

    for iteration in pbar:
        temperature = get_temperature(
            iteration, num_iterations, temp_start, temp_end, temp_anneal_frac
        )

        # Batched rollout
        agent.train()
        batch = play_batch(
            agent, train_envs, temperature, max_total_steps, max_moves, device
        )

        # GRPO loss + gradient step
        loss = compute_grpo_loss(batch, action_entropy_coeff, msg_entropy_coeff)
        optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(agent.parameters(), grad_clip)
        optimizer.step()

        # Progress bar update
        sr = batch.successes.mean()
        pbar.set_postfix(
            sr=f"{sr:.3f}",
            mv=f"{batch.move_counts.mean():.0f}",
            loss=f"{loss.item():.4f}",
            tau=f"{temperature:.1f}",
        )

        # Evaluation
        if iteration > 0 and iteration % eval_every == 0:
            agent.eval()
            with torch.no_grad():
                eval_res = play_batch_eval(
                    agent, val_envs, temp_end, max_total_steps, max_moves, device
                )
            es = eval_res['successes'].mean()
            em = eval_res['move_counts'].mean()
            if es > best_eval_success:
                best_eval_success = es
            pbar.write(
                f"  [eval] it={iteration}  sr={es:.3f}  "
                f"moves={em:.1f}  best={best_eval_success:.3f}"
            )

        # Save checkpoint
        if save_every > 0 and iteration > 0 and iteration % save_every == 0:
            os.makedirs(save_dir, exist_ok=True)
            path = Path(save_dir) / f"agent_{iteration}.pt"
            torch.save({
                'iteration': iteration,
                'agent_state_dict': agent.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_eval_success': best_eval_success,
                'config': {
                    'vocab_size': vocab_size, 'emb_dim': emb_dim,
                    'hidden_dim': hidden_dim, 'num_encoder_layers': num_encoder_layers,
                    'num_gru_layers': num_gru_layers, 'max_moves': max_moves,
                },
            }, path)
            pbar.write(f"  [save] {path}")

    pbar.close()
    return agent


def main():
    p = argparse.ArgumentParser(description="Train emergent language agents")
    p.add_argument('--scramble_depth', type=int, default=5)
    p.add_argument('--goal_depth', type=int, default=3)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--vocab_size', type=int, default=128)
    p.add_argument('--emb_dim', type=int, default=64)
    p.add_argument('--hidden_dim', type=int, default=128)
    p.add_argument('--num_encoder_layers', type=int, default=2)
    p.add_argument('--num_gru_layers', type=int, default=1)
    p.add_argument('--num_iterations', type=int, default=50_000)
    p.add_argument('--episodes_per_batch', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--grad_clip', type=float, default=1.0)
    p.add_argument('--temp_start', type=float, default=2.0)
    p.add_argument('--temp_end', type=float, default=0.5)
    p.add_argument('--max_total_steps', type=int, default=256)
    p.add_argument('--max_moves', type=int, default=64)
    p.add_argument('--action_entropy_coeff', type=float, default=0.01)
    p.add_argument('--msg_entropy_coeff', type=float, default=0.005)
    p.add_argument('--eval_every', type=int, default=1000)
    p.add_argument('--save_every', type=int, default=5000)
    p.add_argument('--save_dir', type=str, default='checkpoints')
    p.add_argument('--device', type=str, default='auto')
    args = p.parse_args()
    train(**vars(args))


if __name__ == '__main__':
    main()
