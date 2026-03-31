"""World-level cube operators.

Each operator is a pure function: CubeState -> CubeState.

12 face/layer turns (front, back, right, left, up, down, each +/-).

All operators are:
    - Invertible (inverse listed in INVERSES dict)
    - Cubie-consistent (permutation stays valid, attributes untouched)
    - Deterministic
    - Composable via apply_sequence()
"""

from .cube_state import CubeState, pos_to_xyz, xyz_to_pos


# ── Core application logic ──────────────────────────────────────────


def _apply_operator(state, pos_map, ori_fn, affected):
    """Apply an operator to a cube state.

    Args:
        state: source CubeState
        pos_map: dict {src_pos: dst_pos} for each moving cubie
        ori_fn: callable(old_ori) -> new_ori for moved cubies
        affected: set of positions that participate in the move

    Returns:
        new CubeState with the operator applied.
    """
    new = state.copy()
    # inv_map[dst] = src: new state at dst comes from old state at src
    inv_map = {dst: src for src, dst in pos_map.items()}
    for dst in affected:
        src = inv_map[dst]
        new.permutation[dst] = state.permutation[src]
        new.orientation[dst] = ori_fn(state.orientation[src])
    return new


def _face_turn(state, positions, coord_fn, ori_fn):
    """Apply a face turn affecting only the given positions."""
    pos_map = {
        p: xyz_to_pos(*coord_fn(*pos_to_xyz(p)))
        for p in positions
    }
    return _apply_operator(state, pos_map, ori_fn, set(positions))


# ── Face / layer turns ─────────────────────────────────────────────
#
# Standard Rubik-like 90-degree face rotations.
# CW is always defined looking at the face from outside the cube.
#
# Face | axis | positions    | CW coord transform          | axis remap
# front  z=1   4,5,6,7        (x,y,z) -> (y, 1-x, z)        x <-> y
# back   z=0   0,1,2,3        (x,y,z) -> (1-y, x, z)        x <-> y
# right  x=1   1,3,5,7        (x,y,z) -> (x, z, 1-y)        y <-> z
# left   x=0   0,2,4,6        (x,y,z) -> (x, 1-z, y)        y <-> z
# up     y=1   2,3,6,7        (x,y,z) -> (z, y, 1-x)        x <-> z
# down   y=0   0,1,4,5        (x,y,z) -> (1-z, y, x)        x <-> z


_FRONT_POS = [4, 5, 6, 7]
_FRONT_ORI = lambda o: (o[1], o[0], o[2])

def front_plus(state):
    return _face_turn(state, _FRONT_POS,
                      lambda x, y, z: (y, 1 - x, z), _FRONT_ORI)

def front_minus(state):
    return _face_turn(state, _FRONT_POS,
                      lambda x, y, z: (1 - y, x, z), _FRONT_ORI)


_RIGHT_POS = [1, 3, 5, 7]
_RIGHT_ORI = lambda o: (o[0], o[2], o[1])

def right_plus(state):
    return _face_turn(state, _RIGHT_POS,
                      lambda x, y, z: (x, z, 1 - y), _RIGHT_ORI)

def right_minus(state):
    return _face_turn(state, _RIGHT_POS,
                      lambda x, y, z: (x, 1 - z, y), _RIGHT_ORI)


_UP_POS = [2, 3, 6, 7]
_UP_ORI = lambda o: (o[2], o[1], o[0])

def up_plus(state):
    return _face_turn(state, _UP_POS,
                      lambda x, y, z: (z, y, 1 - x), _UP_ORI)

def up_minus(state):
    return _face_turn(state, _UP_POS,
                      lambda x, y, z: (1 - z, y, x), _UP_ORI)


_BACK_POS = [0, 1, 2, 3]
_BACK_ORI = lambda o: (o[1], o[0], o[2])

def back_plus(state):
    return _face_turn(state, _BACK_POS,
                      lambda x, y, z: (1 - y, x, z), _BACK_ORI)

def back_minus(state):
    return _face_turn(state, _BACK_POS,
                      lambda x, y, z: (y, 1 - x, z), _BACK_ORI)


_LEFT_POS = [0, 2, 4, 6]
_LEFT_ORI = lambda o: (o[0], o[2], o[1])

def left_plus(state):
    return _face_turn(state, _LEFT_POS,
                      lambda x, y, z: (x, 1 - z, y), _LEFT_ORI)

def left_minus(state):
    return _face_turn(state, _LEFT_POS,
                      lambda x, y, z: (x, z, 1 - y), _LEFT_ORI)


_DOWN_POS = [0, 1, 4, 5]
_DOWN_ORI = lambda o: (o[2], o[1], o[0])

def down_plus(state):
    return _face_turn(state, _DOWN_POS,
                      lambda x, y, z: (1 - z, y, x), _DOWN_ORI)

def down_minus(state):
    return _face_turn(state, _DOWN_POS,
                      lambda x, y, z: (z, y, 1 - x), _DOWN_ORI)


# ── Registry ───────────────────────────────────────────────────────


OPERATORS = {
    'front+': front_plus,  'front-': front_minus,
    'back+':  back_plus,   'back-':  back_minus,
    'right+': right_plus,  'right-': right_minus,
    'left+':  left_plus,   'left-':  left_minus,
    'up+':    up_plus,     'up-':    up_minus,
    'down+':  down_plus,   'down-':  down_minus,
}

INVERSES = {
    'front+': 'front-',  'front-': 'front+',
    'back+':  'back-',   'back-':  'back+',
    'right+': 'right-',  'right-': 'right+',
    'left+':  'left-',   'left-':  'left+',
    'up+':    'up-',     'up-':    'up+',
    'down+':  'down-',   'down-':  'down+',
}


def apply_sequence(state, op_names):
    """Apply a sequence of named operators left to right."""
    for name in op_names:
        state = OPERATORS[name](state)
    return state
