"""Emergent language cube environment.

Two agents (Alice, Bob) observe partial views of a hidden 2x2 cube
and must coordinate through an entangled circuit to reach goal states.

Each episode samples:
    - A fresh cube state (random attributes + scramble)
    - Face assignments: which of the 6 faces each agent sees
    - Goals: jointly-reachable target patterns for each agent's goal face
    - A circuit: the episode-specific wiring from joint actions to operators

Face assignment (6 faces, 6 roles, reshuffled each episode):
    alice_goal   — only Alice sees, her goal is defined here
    alice_extra  — only Alice sees
    bob_goal     — only Bob sees, his goal is defined here
    bob_extra    — only Bob sees
    hidden_1     — neither agent sees
    hidden_2     — neither agent sees

Alice sees 2 faces, Bob sees 2 faces, with zero overlap and 2
completely hidden.  This forces genuine communication: neither agent
can infer the other's observations or goals.

Reward: +1 when both goals are satisfied simultaneously, 0 otherwise.
Episode ends on success or after max_steps (whichever comes first).
"""

import numpy as np
from .cube_state import CubeState, ATTR_DIM
from .operators import OPERATORS, apply_sequence
from .renderer import observe
from .goals import sample_reachable_goals, check_goal
from .action_space import Circuit, CircuitSampler, FACE_TURNS, NOOP

ALL_FACES = ['front', 'back', 'right', 'left', 'up', 'down']


def _sample_face_assignment(rng):
    """Randomly assign 6 faces to 6 roles.

    Returns:
        dict with keys: alice_goal, alice_extra,
                        bob_goal, bob_extra,
                        hidden_1, hidden_2
    """
    faces = list(ALL_FACES)
    rng.shuffle(faces)
    return {
        'alice_goal':  faces[0],
        'alice_extra': faces[1],
        'bob_goal':    faces[2],
        'bob_extra':   faces[3],
        'hidden_1':    faces[4],
        'hidden_2':    faces[5],
    }


class CubeEnv:
    """Two-agent partial-observation cube environment.

    Observations are numpy arrays ready for neural net input:
        alice_obs: (3, 2, 2, ATTR_DIM) — [goal_face, extra_face, goal_target]
        bob_obs:   (3, 2, 2, ATTR_DIM) — [goal_face, extra_face, goal_target]

    The first two slices are the agent's current view of its faces.
    The third slice is the goal target (what the goal face should look like).

    Args:
        scramble_depth: number of random operators applied at reset.
        goal_depth: number of random face turns separating start from goal.
        max_steps: episode length limit.
        circuit_sampler: optional CircuitSampler for train/val splits.
        val_mode: if True and circuit_sampler is provided, sample val circuits.
        seed: random seed.
    """

    def __init__(
        self,
        scramble_depth=5,
        goal_depth=3,
        max_steps=8,
        circuit_sampler=None,
        val_mode=False,
        seed=None,
    ):
        self.scramble_depth = scramble_depth
        self.goal_depth = goal_depth
        self.max_steps = max_steps
        self.circuit_sampler = circuit_sampler
        self.val_mode = val_mode
        self.rng = np.random.default_rng(seed)

        self.state = None
        self.faces = None
        self.goal_a = None
        self.goal_b = None
        self.circuit = None
        self.step_count = 0

    def reset(self):
        """Start a new episode.

        Returns:
            obs: dict with 'alice' and 'bob' numpy arrays,
                 each shaped (3, 2, 2, ATTR_DIM).
        """
        # Fresh cube with random attributes
        self.state = CubeState.solved(rng=self.rng)

        # Random scramble using face turns only
        n = self.rng.integers(1, self.scramble_depth + 1)
        n_ops = len(FACE_TURNS)
        scramble = [FACE_TURNS[int(self.rng.integers(n_ops))] for _ in range(n)]
        self.state = apply_sequence(self.state, scramble)

        # Sample face assignments for this episode
        self.faces = _sample_face_assignment(self.rng)

        # Sample jointly-reachable goals
        self.goal_a, self.goal_b = sample_reachable_goals(
            self.state,
            self.faces['alice_goal'],
            self.faces['bob_goal'],
            self.goal_depth,
            rng=self.rng,
        )

        # Fresh circuit for this episode
        if self.circuit_sampler is not None:
            if self.val_mode:
                self.circuit = self.circuit_sampler.val()
            else:
                self.circuit = self.circuit_sampler.train()
        else:
            self.circuit = Circuit(rng=self.rng)

        self.step_count = 0
        return self._get_obs()

    def joint_step(self, alice_action, bob_action):
        """Resolve joint action through the circuit and apply it.

        Args:
            alice_action: int in {0, 1, 2, 3} (A=0, B=1, C=2, D=3)
            bob_action:   int in {0, 1, 2, 3} (A=0, B=1, C=2, D=3)

        Returns:
            obs: dict with 'alice' and 'bob' observation arrays.
            reward: float, +1 if both goals satisfied simultaneously, else 0.
            terminated: bool, True if both_done or truncated.
            info: dict with diagnostic flags (no circuit info).
        """
        op_name = self.circuit.lookup(alice_action, bob_action)

        if op_name != NOOP:
            self.state = OPERATORS[op_name](self.state)
        self.step_count += 1

        obs = self._get_obs()
        done_a = check_goal(obs['alice'][0], self.goal_a)
        done_b = check_goal(obs['bob'][0], self.goal_b)
        both_done = done_a and done_b
        truncated = self.step_count >= self.max_steps
        terminated = both_done or truncated

        reward = 1.0 if both_done else 0.0

        info = {
            'alice_done': done_a,
            'bob_done': done_b,
            'both_done': both_done,
            'truncated': truncated,
            'step': self.step_count,
        }
        return obs, reward, terminated, info

    def step(self, operator_name: str):
        """Apply a world operator directly (for debugging/visualization).

        Args:
            operator_name: key from OPERATORS dict, or 'noop'.

        Returns:
            obs, reward, terminated, info (same format as joint_step).
        """
        if operator_name != NOOP:
            self.state = OPERATORS[operator_name](self.state)
        self.step_count += 1

        obs = self._get_obs()
        done_a = check_goal(obs['alice'][0], self.goal_a)
        done_b = check_goal(obs['bob'][0], self.goal_b)
        both_done = done_a and done_b
        truncated = self.step_count >= self.max_steps
        terminated = both_done or truncated

        reward = 1.0 if both_done else 0.0

        info = {
            'alice_done': done_a,
            'bob_done': done_b,
            'both_done': both_done,
            'truncated': truncated,
            'step': self.step_count,
        }
        return obs, reward, terminated, info

    def _get_obs(self):
        """Build tensor observations for each agent.

        Each agent's observation is a (3, 2, 2, ATTR_DIM) array:
            [0] = current goal face
            [1] = current extra face
            [2] = goal target (what goal face should look like)
        """
        return {
            'alice': np.stack([
                observe(self.state, self.faces['alice_goal']),
                observe(self.state, self.faces['alice_extra']),
                self.goal_a,
            ]),
            'bob': np.stack([
                observe(self.state, self.faces['bob_goal']),
                observe(self.state, self.faces['bob_extra']),
                self.goal_b,
            ]),
        }

    def get_goals(self):
        return {'alice': self.goal_a, 'bob': self.goal_b}

    def get_faces(self):
        """Expose face assignments for debugging/analysis."""
        return dict(self.faces)

    def get_state(self):
        """Expose hidden state for debugging/analysis."""
        return self.state
