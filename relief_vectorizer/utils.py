import numpy as np 
import logging

from typing import Tuple, List

logger = logging.getLogger(__name__)

def _angle_diff(a1, a2):
    diff = abs(a1 - a2) % (2 * np.pi)
    return 2 * np.pi - diff if diff > np.pi else diff

def _read_tfw(tfw_path: str) -> Tuple[float, float, float, float, float, float]:
    with open(tfw_path, 'r') as f:
        params = [float(line.strip()) for line in f if line.strip()]
    if len(params) < 6:
        raise ValueError(f"TFW должен содержать 6 параметров, получено: {len(params)}")
    return params[:6]

def _trace_component(pts_set: set, dirs: list, start_pt: tuple) -> List[tuple]:
    path = [start_pt]
    visited = {start_pt}
    cy, cx = start_pt

    while True:
        moved = False
        for dy, dx in dirs:
            ny, nx = cy + dy, cx + dx
            if (ny, nx) in pts_set and (ny, nx) not in visited:
                path.append((ny, nx))
                visited.add((ny, nx))
                cy, cx = ny, nx
                moved = True
                break
        if not moved:
            break

    if len(visited) < len(pts_set):
        cy, cx = path[-1]
        while True:
            moved = False
            for dy, dx in dirs:
                ny, nx = cy + dy, cx + dx
                if (ny, nx) in pts_set and (ny, nx) not in visited:
                    path.append((ny, nx))
                    visited.add((ny, nx))
                    cy, cx = ny, nx
                    moved = True
                    break
            if not moved:
                break
    return path