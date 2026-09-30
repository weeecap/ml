import numpy as np
import networkx as nx 
import logging
import cv2
from skimage.morphology import skeletonize

from typing import Tuple, List, Set
from scipy.ndimage import convolve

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

def _trace_component(pts_set: Set[Tuple[int, int]], min_branch_len: int = 5) -> List[List[Tuple[int, int]]]:
    if not pts_set:
        return []

    G = nx.Graph()
    G.add_nodes_from(pts_set)
    directions = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,-1),(-1,1),(1,1)]
    for y, x in pts_set:
        for dy, dx in directions:
            nb = (y + dy, x + dx)
            if nb in pts_set:
                G.add_edge((y, x), nb)

    changed = True
    while changed:
        changed = False
        leaves = [n for n, d in G.degree() if d == 1]
        if not leaves:
            break
            
        for leaf in leaves:
            if leaf not in G:
                continue
                
            path = [leaf]
            curr = leaf
            prev = None
            while True:
                neighbors = [nb for nb in G.neighbors(curr) if nb != prev]
                if not neighbors:
                    break
                nxt = neighbors[0]
                path.append(nxt)
                prev = curr
                curr = nxt
                if G.degree(curr) != 2:
                    break
                    
            if len(path) < min_branch_len:
                G.remove_nodes_from(path[:-1])
                changed = True

    if not G.nodes:
        return []

    critical_nodes = {n for n in G.nodes if G.degree(n) != 2}

    if not critical_nodes:
        start = next(iter(G.nodes))
        path = [start]
        curr = start
        prev = None
        while True:
            nbrs = [n for n in G.neighbors(curr) if n != prev]
            if not nbrs: break
            nxt = nbrs[0]
            path.append(nxt)
            prev = curr
            curr = nxt
            if curr == start: break
        return [path]

    paths = []
    visited_edges = set()

    for node in critical_nodes:
        for neighbor in G.neighbors(node):
            edge = tuple(sorted((node, neighbor)))
            if edge in visited_edges:
                continue

            path = [node, neighbor]
            visited_edges.add(edge)
            curr = neighbor
            prev = node

            while G.degree(curr) == 2:
                next_candidates = [nb for nb in G.neighbors(curr) if nb != prev]
                if not next_candidates:
                    break
                nxt = next_candidates[0]
                path.append(nxt)
                visited_edges.add(tuple(sorted((curr, nxt))))
                prev = curr
                curr = nxt

            paths.append(path)

    return paths

def cleanup_junctions(skeleton):
    
    kernel = np.ones((3,3), np.uint8)
    dilated = cv2.dilate(skeleton.astype(np.uint8), kernel, iterations=1)
    cleaned = skeletonize(dilated > 0)
    
    return cleaned