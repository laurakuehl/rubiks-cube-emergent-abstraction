"""Shared-weight GRU agent for emergent language cube coordination.

A single SharedAgent instance serves as both Alice and Bob — they share
weights but maintain separate hidden states. Each step, the agent takes
an observation, the partner's previous message (as a soft embedding),
and its own previous action, then outputs a message token and an action.

Messages use Gumbel-Softmax (straight-through) for differentiable
communication; actions use categorical sampling (trained via REINFORCE).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class SharedAgent(nn.Module):

    def __init__(
        self,
        vocab_size: int = 128,
        emb_dim: int = 64,
        hidden_dim: int = 128,
        num_actions: int = 4,
        num_encoder_layers: int = 2,
        num_gru_layers: int = 1,
        # Observation structure: (3 channels, 2 rows, 2 cols, 2 attrs)
        # = 12 facelets, each with color (0-3) and shape (0-3)
        num_colors: int = 4,
        num_shapes: int = 4,
        attr_emb_dim: int = 8,
        num_facelets: int = 12,  # 3 channels × 2 × 2
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.emb_dim = emb_dim
        self.hidden_dim = hidden_dim
        self.num_actions = num_actions
        self.num_gru_layers = num_gru_layers

        # Observation attribute embeddings (categorical, not ordinal)
        self.color_embed = nn.Embedding(num_colors, attr_emb_dim)
        self.shape_embed = nn.Embedding(num_shapes, attr_emb_dim)

        # Observation encoder: embedded facelets → MLP
        obs_embed_size = num_facelets * 2 * attr_emb_dim  # 12 × 2 × 8 = 192
        encoder_layers = []
        in_dim = obs_embed_size
        for i in range(num_encoder_layers):
            out_dim = emb_dim
            encoder_layers.append(nn.Linear(in_dim, out_dim))
            if i < num_encoder_layers - 1:
                encoder_layers.append(nn.ReLU())
            in_dim = out_dim
        self.obs_encoder = nn.Sequential(*encoder_layers)

        # Message embedding: index 0 = <start> sentinel
        self.msg_embedding = nn.Embedding(vocab_size + 1, emb_dim)

        # Previous action embedding: index 0 = no-previous-action sentinel
        self.action_embedding = nn.Embedding(num_actions + 1, emb_dim)

        # Recurrent core
        self.gru = nn.GRU(
            input_size=3 * emb_dim,
            hidden_size=hidden_dim,
            num_layers=num_gru_layers,
            batch_first=True,
        )

        # Output heads
        self.msg_head = nn.Linear(hidden_dim, vocab_size)
        self.action_head = nn.Linear(hidden_dim, num_actions)

    def _encode_obs(self, obs):
        """Encode observation using learned attribute embeddings.

        Args:
            obs: (B, 3, 2, 2, 2) — last dim is (color_idx, shape_idx), values 0-3.

        Returns:
            (B, emb_dim) observation embedding.
        """
        B = obs.shape[0]

        # Split attributes: (B, 3, 2, 2) each
        colors = obs[:, :, :, :, 0].long()
        shapes = obs[:, :, :, :, 1].long()

        # Embed: (B, 3, 2, 2, attr_emb_dim) each
        color_embs = self.color_embed(colors)
        shape_embs = self.shape_embed(shapes)

        # Concatenate per facelet and flatten: (B, 12 * 2 * attr_emb_dim)
        facelet_embs = torch.cat([color_embs, shape_embs], dim=-1)
        flat = facelet_embs.reshape(B, -1)

        return self.obs_encoder(flat)

    def forward(self, obs, received_msg_emb, prev_action, hidden, temperature=1.0):
        """Single-step forward pass.

        Args:
            obs:              (B, 3, 2, 2, 2) float — agent's observation tensor.
            received_msg_emb: (B, emb_dim) float — partner's soft message embedding,
                              or None at t=0 (uses sentinel).
            prev_action:      (B,) long — previous action index + 1, or 0 sentinel.
            hidden:           (num_gru_layers, B, hidden_dim) or None — GRU hidden state.
            temperature:      Gumbel-Softmax temperature.

        Returns:
            msg_soft_emb:     (B, emb_dim) — soft embedding to send to partner.
            action:           (B,) long — sampled action (0..3).
            action_log_prob:  (B,) — log-probability of sampled action.
            action_entropy:   (B,) — entropy of action distribution.
            msg_entropy:      (B,) — entropy of message distribution.
            hidden_out:       (num_gru_layers, B, hidden_dim) — updated GRU state.
        """
        B = obs.shape[0]
        device = obs.device

        # 1. Encode observation
        obs_emb = self._encode_obs(obs)  # (B, emb_dim)

        # 2. Message input
        if received_msg_emb is None:
            msg_input = self.msg_embedding(torch.zeros(B, dtype=torch.long, device=device))
        else:
            msg_input = received_msg_emb  # (B, emb_dim), differentiable from partner

        # 3. Previous action input
        act_input = self.action_embedding(prev_action)  # (B, emb_dim)

        # 4. GRU step
        gru_in = torch.cat([obs_emb, msg_input, act_input], dim=-1)  # (B, 3*emb_dim)
        gru_in = gru_in.unsqueeze(1)  # (B, 1, 3*emb_dim)

        if hidden is None:
            hidden = torch.zeros(self.num_gru_layers, B, self.hidden_dim, device=device)

        gru_out, hidden_out = self.gru(gru_in, hidden)
        h = gru_out.squeeze(1)  # (B, hidden_dim)

        # 5. Message head: Gumbel-Softmax → soft embedding
        msg_logits = self.msg_head(h)  # (B, vocab_size)
        msg_gumbel = F.gumbel_softmax(msg_logits, tau=temperature, hard=True, dim=-1)

        # Soft embedding: weighted sum of embedding rows (skip sentinel row 0)
        msg_soft_emb = msg_gumbel @ self.msg_embedding.weight[1:]  # (B, emb_dim)

        # Message entropy (from the pre-gumbel logits)
        msg_probs = F.softmax(msg_logits, dim=-1)
        msg_entropy = -(msg_probs * (msg_probs + 1e-10).log()).sum(dim=-1)  # (B,)

        # 6. Action head: categorical sampling
        action_logits = self.action_head(h)  # (B, num_actions)
        action_dist = Categorical(logits=action_logits)
        action = action_dist.sample()  # (B,)
        action_log_prob = action_dist.log_prob(action)  # (B,)
        action_entropy = action_dist.entropy()  # (B,)

        return msg_soft_emb, action, action_log_prob, action_entropy, msg_entropy, hidden_out

    def act_greedy(self, obs, received_msg_emb, prev_action, hidden, temperature=0.5):
        """Greedy action selection for evaluation (no sampling noise on actions)."""
        B = obs.shape[0]
        device = obs.device

        obs_emb = self._encode_obs(obs)

        if received_msg_emb is None:
            msg_input = self.msg_embedding(torch.zeros(B, dtype=torch.long, device=device))
        else:
            msg_input = received_msg_emb

        act_input = self.action_embedding(prev_action)

        gru_in = torch.cat([obs_emb, msg_input, act_input], dim=-1).unsqueeze(1)

        if hidden is None:
            hidden = torch.zeros(self.num_gru_layers, B, self.hidden_dim, device=device)

        gru_out, hidden_out = self.gru(gru_in, hidden)
        h = gru_out.squeeze(1)

        msg_logits = self.msg_head(h)
        msg_gumbel = F.gumbel_softmax(msg_logits, tau=temperature, hard=True, dim=-1)
        msg_soft_emb = msg_gumbel @ self.msg_embedding.weight[1:]

        action_logits = self.action_head(h)
        action = action_logits.argmax(dim=-1)  # greedy

        return msg_soft_emb, action, hidden_out
