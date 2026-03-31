"""Entangled action space for two-agent cube control.

Each agent chooses one of 4 actions (A, B, C, D, internally 0-3) per
step.  Their joint actions index a 4x4 **circuit table** that maps to
one of 16 slots.  The circuit is resampled every episode -- agents must
probe and communicate to discover the wiring.

Operator pool (16 slots):
    12 face turns  + 4 no-ops (identity)
    front+/-, back+/-, right+/-, left+/-, up+/-, down+/-,
    noop, noop, noop, noop

The 4 no-ops are dead cells that waste a step -- agents must learn
to avoid them while coordinating on the 12 real moves.

CircuitSampler:
    Manages train/val split.  Random circuits are split by seed parity:
    seeds hashing into the bottom 10% of a deterministic hash are held
    out for validation.
"""

import hashlib
import numpy as np

FACE_TURNS = [
    'front+', 'front-', 'back+', 'back-',
    'right+', 'right-', 'left+', 'left-',
    'up+',    'up-',    'down+', 'down-',
]

NOOP = 'noop'

ALL_OPERATORS = FACE_TURNS + [NOOP, NOOP, NOOP, NOOP]


def _is_val_seed(seed, val_fraction=0.1):
    """Deterministic hash-based split: True if seed belongs to val set."""
    h = hashlib.sha256(str(seed).encode()).hexdigest()
    return (int(h, 16) % 1000) < int(val_fraction * 1000)


def _validate_circuit(table):
    """Check that a 4x4 circuit table has exactly the 12 face turns + 4 noops."""
    flat = list(table.flat)
    face_set = set(FACE_TURNS)
    faces_found = [x for x in flat if x != NOOP]
    noops_found = [x for x in flat if x == NOOP]
    assert set(faces_found) == face_set, f"missing face turns: {face_set - set(faces_found)}"
    assert len(faces_found) == 12, f"expected 12 face turns, got {len(faces_found)}"
    assert len(noops_found) == 4, f"expected 4 noops, got {len(noops_found)}"


# ── Structured noop patterns ──────────────────────────────────────

def _noop_main_diagonal():
    """Cells where a == b."""
    return [(i, i) for i in range(4)]

def _noop_anti_diagonal():
    """Cells where a + b == 3."""
    return [(i, 3 - i) for i in range(4)]


# Diagonal noop patterns only — a single binary latent variable per episode
NOOP_PATTERNS = [
    ('main_diag', _noop_main_diagonal),
    ('anti_diag', _noop_anti_diagonal),
]


def _sample_noop_pattern(rng):
    """Pick a random noop pattern and return (name, list of 4 cells)."""
    idx = int(rng.integers(len(NOOP_PATTERNS)))
    name, fn = NOOP_PATTERNS[idx]
    return name, fn()


class Circuit:
    """Episode-specific wiring from joint bits to operators.

    Each episode, a structured noop pattern is sampled (main diagonal or
    anti-diagonal), then the 12 face turns are randomly assigned to the
    remaining 12 cells.

    Attributes:
        table: 4x4 numpy array of operator names.
        family: 'random' for all circuits.
        noop_pattern: name of the noop pattern (e.g. 'main_diag', 'anti_diag').

    Args:
        rng: numpy random generator (or seed).
    """

    def __init__(self, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        elif isinstance(rng, (int, np.integer)):
            rng = np.random.default_rng(rng)

        # Sample a structured noop pattern
        self.noop_pattern, noop_cells = _sample_noop_pattern(rng)
        noop_set = set(noop_cells)

        # Fill the table
        self.table = np.empty((4, 4), dtype=object)
        live_cells = [(a, b) for a in range(4) for b in range(4)
                      if (a, b) not in noop_set]

        # Random permutation of face turns into the 12 live cells
        perm = rng.permutation(len(FACE_TURNS))
        for idx, (a, b) in enumerate(live_cells):
            self.table[a, b] = FACE_TURNS[perm[idx]]

        # Fill noop cells
        for a, b in noop_cells:
            self.table[a, b] = NOOP

        self.family = 'random'

    def lookup(self, alice_bits, bob_bits):
        """Resolve joint action to an operator name.

        Args:
            alice_bits: int in {0, 1, 2, 3}
            bob_bits:   int in {0, 1, 2, 3}

        Returns:
            operator name (str).
        """
        return self.table[alice_bits, bob_bits]

    def inverse_lookup(self, operator_name):
        """Find which (alice_bits, bob_bits) pair yields this operator.

        Returns:
            (alice_bits, bob_bits) tuple, or None if not found.
        """
        locs = np.argwhere(self.table == operator_name)
        if len(locs) == 0:
            return None
        return int(locs[0][0]), int(locs[0][1])

    def __repr__(self):
        ACTION_LABELS = ['A', 'B', 'C', 'D']
        rows = []
        rows.append(f'Circuit({self.family}, noop={self.noop_pattern})')
        rows.append('         Bob')
        rows.append('           A       B       C       D')
        for a in range(4):
            cells = [f'{self.table[a, b]:>7s}' for b in range(4)]
            label = ACTION_LABELS[a]
            rows.append(f'Alice  {label} [{"".join(cells)} ]')
        return '\n'.join(rows)


class CircuitSampler:
    """Manages train/val circuit split.

    Random circuits are split by a deterministic hash: ~10% of seeds
    go to validation.

    Args:
        val_fraction: fraction of random seeds reserved for val (default 0.1).
        seed: master seed for reproducibility.
    """

    def __init__(self, val_fraction=0.1, seed=None):
        self.val_fraction = val_fraction
        self.rng = np.random.default_rng(seed)
        self._master_seed = seed

    def train(self):
        """Sample a random circuit guaranteed to be in the train split."""
        while True:
            seed = int(self.rng.integers(2**63))
            if not _is_val_seed(seed, self.val_fraction):
                return Circuit(rng=seed)

    def val_random(self):
        """Sample a random circuit guaranteed to be in the val split."""
        while True:
            seed = int(self.rng.integers(2**63))
            if _is_val_seed(seed, self.val_fraction):
                return Circuit(rng=seed)

    def val(self):
        """Sample a validation circuit."""
        return self.val_random()
