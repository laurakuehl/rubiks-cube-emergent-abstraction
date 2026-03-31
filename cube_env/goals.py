"""Goal sampling and face-pattern matching.

Goals are jointly-compatible target patterns for Alice and Bob.
They are sampled by applying a random sequence of face turns to the
current cube state, then reading the resulting face patterns at each
agent's goal face.  This guarantees joint reachability by construction.
"""

import numpy as np
from .cube_state import ATTR_DIM
from .action_space import FACE_TURNS


def sample_reachable_goals(state, face_a, face_b, depth, rng=None):
    """Sample jointly-reachable goal patterns for both agents.

    Applies a random sequence of face turns (length = depth) to the
    current state, then reads the goal faces.  The resulting goals are
    jointly satisfiable because they come from a single valid cube state.

    To avoid trivially-satisfied goals (already matching at the start),
    the function resamples if the target state matches the initial state
    on both goal faces.

    Args:
        state: current CubeState (after scramble).
        face_a: name of Alice's goal face.
        face_b: name of Bob's goal face.
        depth: number of random face turns to apply.
        rng: numpy Generator.

    Returns:
        (goal_a, goal_b): each a (2, 2, ATTR_DIM) int array.
    """
    from .operators import OPERATORS
    from .renderer import observe

    if rng is None:
        rng = np.random.default_rng()

    n_ops = len(FACE_TURNS)
    init_a = observe(state, face_a)
    init_b = observe(state, face_b)

    for _attempt in range(100):
        target = state.copy()
        for _ in range(depth):
            op_name = FACE_TURNS[int(rng.integers(n_ops))]
            target = OPERATORS[op_name](target)

        goal_a = observe(target, face_a).copy()
        goal_b = observe(target, face_b).copy()

        # Reject if both goals are already satisfied (trivial episode)
        if np.array_equal(goal_a, init_a) and np.array_equal(goal_b, init_b):
            continue
        return goal_a, goal_b

    # Fallback: return the last sample even if trivial (extremely unlikely)
    return goal_a, goal_b


def check_goal(observation: np.ndarray, goal: np.ndarray) -> bool:
    """Check if an observation exactly matches a goal pattern."""
    return bool(np.array_equal(observation, goal))
