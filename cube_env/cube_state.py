"""2x2 Cube state representation.

Cubie positions indexed by (x, y, z) in {0,1}^3:
    pos = x + 2*y + 4*z

    0: (0,0,0) = Left-Down-Back     (LDB)
    1: (1,0,0) = Right-Down-Back    (RDB)
    2: (0,1,0) = Left-Up-Back       (LUB)
    3: (1,1,0) = Right-Up-Back      (RUB)
    4: (0,0,1) = Left-Down-Front    (LDF)
    5: (1,0,1) = Right-Down-Front   (RDF)
    6: (0,1,1) = Left-Up-Front      (LUF)
    7: (1,1,1) = Right-Up-Front     (RUF)

Each cubie has 3 facelets for axes (x=0, y=1, z=2).

Orientation is a permutation (a, b, c) of (0, 1, 2):
    ori[world_axis] = cubie's original facelet index visible on that axis.
    Identity orientation: (0, 1, 2).

The sign/direction of each facelet is determined by the cubie's position,
not stored in the orientation. At position (px, py, pz):
    - x-facelet points left if px=0, right if px=1
    - y-facelet points down if py=0, up if py=1
    - z-facelet points back if pz=0, front if pz=1

Facelet attributes: each facelet carries (color_bit, shape_bit).
"""

import numpy as np
from dataclasses import dataclass
from typing import Tuple, Dict

NUM_CUBIES = 8
NUM_AXES = 3
ATTR_DIM = 2    # (color_idx, shape_idx)
NUM_COLORS = 4
NUM_SHAPES = 4


def pos_to_xyz(pos: int) -> Tuple[int, int, int]:
    """Position index to (x, y, z) coordinates."""
    return (pos & 1, (pos >> 1) & 1, (pos >> 2) & 1)


def xyz_to_pos(x: int, y: int, z: int) -> int:
    """(x, y, z) coordinates to position index."""
    return x + 2 * y + 4 * z


# All 6 valid orientations (permutations of 3 elements)
ORIENTATIONS = [
    (0, 1, 2), (0, 2, 1), (1, 0, 2),
    (1, 2, 0), (2, 0, 1), (2, 1, 0),
]


def compose_ori(outer, inner):
    """Compose two orientation permutations: result[i] = outer[inner[i]]."""
    return tuple(outer[inner[i]] for i in range(3))


def invert_ori(ori):
    """Invert an orientation permutation."""
    inv = [0, 0, 0]
    for i in range(3):
        inv[ori[i]] = i
    return tuple(inv)


# Face specifications: for each face, which positions form the 2x2 grid
# and which axis provides the visible facelet.
# Grid is [row][col]: row 0 = top, col 0 = left from the viewer's perspective.
FACE_SPECS = {
    'front': {   # +z face, viewer at +z
        'axis': 2,
        'positions': [[6, 7], [4, 5]],
    },
    'back': {    # -z face, viewer at -z (x mirrored)
        'axis': 2,
        'positions': [[3, 2], [1, 0]],
    },
    'right': {   # +x face, viewer at +x
        'axis': 0,
        'positions': [[7, 3], [5, 1]],
    },
    'left': {    # -x face, viewer at -x (z mirrored)
        'axis': 0,
        'positions': [[2, 6], [0, 4]],
    },
    'up': {      # +y face, viewer at +y (looking down)
        'axis': 1,
        'positions': [[2, 3], [6, 7]],
    },
    'down': {    # -y face, viewer at -y (looking up)
        'axis': 1,
        'positions': [[4, 5], [0, 1]],
    },
}

# Labels for human-readable output
POS_LABELS = ['LDB', 'RDB', 'LUB', 'RUB', 'LDF', 'RDF', 'LUF', 'RUF']
FACE_NAMES = ['front', 'back', 'right', 'left', 'up', 'down']


@dataclass
class CubeState:
    """Complete state of a 2x2 cube.

    Attributes:
        permutation: length-8 list, permutation[pos] = cubie id at that position.
        orientation: length-8 list of 3-tuples, orientation of cubie at each position.
        attributes: (8, 3, 2) int array, attributes[cubie][facelet] = (color, shape).
    """
    permutation: list
    orientation: list
    attributes: np.ndarray

    @staticmethod
    def solved(rng=None):
        """Create a solved cube (identity permutation/orientation) with random attributes."""
        if rng is None:
            rng = np.random.default_rng()
        attrs = np.stack([
            rng.integers(0, NUM_COLORS, size=(NUM_CUBIES, NUM_AXES)),
            rng.integers(0, NUM_SHAPES, size=(NUM_CUBIES, NUM_AXES)),
        ], axis=-1)
        return CubeState(
            permutation=list(range(8)),
            orientation=[(0, 1, 2)] * 8,
            attributes=attrs,
        )

    def copy(self):
        return CubeState(
            permutation=self.permutation.copy(),
            orientation=self.orientation.copy(),
            attributes=self.attributes.copy(),
        )

    def get_facelet(self, pos: int, axis: int) -> np.ndarray:
        """Get attribute vector of the facelet visible at `pos` on `axis`.

        Returns: 1D array of length ATTR_DIM.
        """
        cubie = self.permutation[pos]
        original_facelet = self.orientation[pos][axis]
        return self.attributes[cubie][original_facelet]

    def render_face(self, face_name: str) -> np.ndarray:
        """Render a single face as a 2x2 grid of facelet attributes.

        Returns: (2, 2, ATTR_DIM) int array.
        """
        spec = FACE_SPECS[face_name]
        grid = np.zeros((2, 2, ATTR_DIM), dtype=int)
        for r in range(2):
            for c in range(2):
                pos = spec['positions'][r][c]
                grid[r, c] = self.get_facelet(pos, spec['axis'])
        return grid

    def render_faces(self) -> Dict[str, np.ndarray]:
        """Render all 6 faces."""
        return {name: self.render_face(name) for name in FACE_NAMES}

    def __repr__(self):
        lines = ['CubeState:']
        for pos in range(8):
            cubie = self.permutation[pos]
            ori = self.orientation[pos]
            lines.append(f'  pos {pos} ({POS_LABELS[pos]}): '
                         f'cubie={cubie} ori={ori}')
        return '\n'.join(lines)
