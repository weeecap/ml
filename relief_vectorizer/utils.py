import numpy as np 
import logging

from typing import Tuple, List, Set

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

def _trace_component(pts_set: Set[Tuple[int, int]], dirs: List[Tuple[int, int]], start_pt: Tuple[int, int]) -> List[List[Tuple[int, int]]]:

    if not pts_set:
        return []

    # 1. Строим граф смежности
    graph = {pt: [] for pt in pts_set}
    for y, x in pts_set:
        for dy, dx in dirs:
            nb = (y + dy, x + dx)
            if nb in pts_set:
                graph[(y, x)].append(nb)

    # 2. Находим критические узлы (степень != 2) и изолированные точки
    critical_nodes = [n for n, nbrs in graph.items() if len(nbrs) != 2]
    isolated_nodes = [n for n, nbrs in graph.items() if len(nbrs) == 0]

    paths: List[List[Tuple[int, int]]] = []
    visited_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    def _mark_edge(u: Tuple[int, int], v: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return (u, v) if u < v else (v, u)

    def _walk_from(start_node: Tuple[int, int]) -> List[Tuple[int, int]]:
        path = [start_node]
        curr = start_node
        while True:
            next_node = None
            for nb in graph[curr]:
                edge = _mark_edge(curr, nb)
                if edge not in visited_edges:
                    next_node = nb
                    visited_edges.add(edge)
                    break
            if next_node is None:
                break
            path.append(next_node)
            curr = next_node
        return path

    # 3. Изолированные пиксели (степень 0)
    for pt in isolated_nodes:
        paths.append([pt])

    # 4. Если нет критических узлов -> простой цикл или одиночная линия
    if not critical_nodes:
        paths.append(_walk_from(start_pt))
        return paths

    # 5. Обход всех рёбер между критическими узлами
    for node in critical_nodes:
        while any(_mark_edge(node, nb) not in visited_edges for nb in graph[node]):
            p = _walk_from(node)
            if len(p) > 1:
                paths.append(p)

    return paths