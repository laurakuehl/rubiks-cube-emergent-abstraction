"""Camera-based observation extraction.

Cameras are fixed in world coordinates. Each camera direction maps to a
cube face. Face turn operators shuffle cubies within layers, so the camera
sees different content after each turn.
"""

import numpy as np
from .cube_state import CubeState, FACE_SPECS, ATTR_DIM

# Map camera direction labels to face names
CAMERA_TO_FACE = {
    '+x': 'right',  '-x': 'left',
    '+y': 'up',     '-y': 'down',
    '+z': 'front',  '-z': 'back',
}


def observe(state: CubeState, camera: str) -> np.ndarray:
    """Extract the 2x2 observation for a camera.

    Args:
        state: current cube state.
        camera: face name ('front', 'right', ...) or direction ('+z', '+x', ...).

    Returns:
        (2, 2, ATTR_DIM) int array of facelet attributes.
    """
    if camera in CAMERA_TO_FACE:
        camera = CAMERA_TO_FACE[camera]
    return state.render_face(camera)
