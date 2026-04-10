import cv2
import numpy as np 
import networkx as netx
from typing import Optional, Tuple, Set, List

from config import logger

def remove_labels(binary, max_aspect:int = 7, min_ff:float=0.15, max_ff:float=0.60):
    img_uint8 = (binary*255).astype(np.uint8)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(img_uint8, connectivity=8)
    
    mask = np.ones_like(binary, dtype=bool)

    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]

        # Проверка ширины/высоты удалена, ломает инвариантивность 
        # При необходимости проверки осевых пропорций - вернуть 

        # w = stats[i, cv2.CC_STAT_WIDTH]
        # h = stats[i, cv2.CC_STAT_HEIGHT]

        # if h == 0 or w == 0:continue
        # aspect = h/w
        # if not (min_aspect <= aspect <= max_aspect):
        #     continue

        comp_mask = (labels == i).astype(np.uint8)
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours: continue
        cnt = contours[0]

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0: continue
        
        form_factor = (4 * np.pi * area) / (perimeter ** 2)
        if not (min_ff <= form_factor <= max_ff):
            continue  
            
        rect = cv2.minAreaRect(cnt)
        w,h = rect[1]
        if w == 0 or h == 0: continue
        aspect = max(w, h) / min(w, h)
        if aspect > max_aspect:
            continue

        mask[labels == i] = False
    return binary & mask


def remove_bergstriches(
    skeleton: np.ndarray, 
    min_len: int = 5, 
    max_len: int = 30, 
    debug_path: Optional[str] = None
    ) -> np.ndarray:
    
    h, w = skeleton.shape
    skel = skeleton.copy().astype(np.uint8)
    
    if np.sum(skel) == 0:
        logger.info("Skeleton is empty.")
        return skeleton > 0
            
    G = netx.Graph()
    nodes = np.argwhere(skel == 1)
    G.add_nodes_from(map(tuple, nodes))
    
    directions = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,-1),(-1,1),(1,1)]
    for y, x in nodes:
        for dy, dx in directions:
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] == 1:
                weight = np.sqrt(dy**2 + dx**2)
                G.add_edge((y, x), (ny, nx), weight=weight)

    logger.info(f"📊 Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    initial_leaves = [n for n in G.nodes if G.degree(n) == 1]
    logger.info(f"Initial leaves: {len(initial_leaves)}")
    if len(initial_leaves) == 0:
        logger.warning("No degree-1 nodes found. Skeleton may have loops or thickness >1px.")
        return skeleton > 0

    removed_nodes: Set[Tuple[int, int]] = set()
    changed = True
    
    while changed:
        changed = False
        leaves = [n for n in G.nodes if n not in removed_nodes and 
                  sum(1 for nb in G.neighbors(n) if nb not in removed_nodes) == 1]
        
        if not leaves:
            break
            
        for leaf in leaves:
            if leaf in removed_nodes: continue
            
            path: List[Tuple[int, int]] = [leaf]
            curr = leaf
            
            while True:
                neighbors = [nb for nb in G.neighbors(curr) if nb not in removed_nodes and nb not in path]
                if len(neighbors) == 0: break
                elif len(neighbors) == 1:
                    nxt = neighbors[0]
                    path.append(nxt)
                    curr = nxt
                    eff_degree = sum(1 for nb in G.neighbors(curr) if nb not in removed_nodes)
                    if eff_degree != 2: break  
                else: break
                
            if len(path) < 2: continue
            
            length = sum(G[path[i]][path[i+1]]['weight'] for i in range(len(path)-1))
            
            if length <= max_len:
                logger.info(f"Branch len: {length:.1f} px | min:{min_len} max:{max_len}")
                
            if min_len <= length <= max_len:
                for node in path[:-1]:  
                    removed_nodes.add(node)
                changed = True
                
    logger.info(f"Removed {len(removed_nodes)} pixels")
    
    keep_mask = np.zeros((h, w), dtype=bool)
    for y, x in G.nodes():
        if (y, x) not in removed_nodes:
            keep_mask[y, x] = True
            
    if debug_path:
        dbg = np.zeros((h, w, 3), dtype=np.uint8)
        dbg[keep_mask] = [255, 255, 255]
        for y, x in removed_nodes: dbg[y, x] = [0, 0, 255]
        cv2.imwrite(debug_path, dbg)
        
    return keep_mask