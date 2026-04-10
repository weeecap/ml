import cv2 
import numpy as np
from scipy.ndimage import convolve
from scipy.spatial import cKDTree

from utils import _angle_diff, logger

def fill_gaps(skelet, max_gap=45, angle_tol=1.2, debug_path='filled.png', diagnostic=False):
    diagnostic = True
    h, w = skelet.shape
    skel = skelet.copy().astype(np.uint8)
    
    kernel = np.array([[1, 1, 1],
                       [1, 0, 1],
                       [1, 1, 1]], dtype=np.uint8)
    

    neighbor_count = convolve(skel, kernel, mode='constant', cval=0)
    skel[(skel == 1) & (neighbor_count == 0)] = 0 


    is_endpoint = (skel == 1) & (neighbor_count == 1)
    endpoints = np.argwhere(is_endpoint)
    
    if len(endpoints) < 2:
        if diagnostic: logger.info("Эндпоинты не найдены")
        return skelet > 0
        
    tree = cKDTree(endpoints)
    pairs_idx = list(tree.query_pairs(r=max_gap))
    
    scored_pairs = []
    for i, j in pairs_idx:
        p1, p2 = endpoints[i], endpoints[j]
        dist = np.linalg.norm(p1 - p2)
        scored_pairs.append((dist, i, j))
    
    scored_pairs.sort() 

    def get_tangent_along(pt, max_steps=6):
        y, x = pt
        path = [(y, x)]
        visited = {(y, x)}
        cy, cx = y, x
        dirs = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(1,-1),(-1,1),(1,1)]
        
        for _ in range(max_steps):
            nxt = []
            for dy, dx in dirs:
                ny, nx = cy+dy, cx+dx
                if 0<=ny<h and 0<=nx<w and skel[ny,nx]==1 and (ny,nx) not in visited:
                    nxt.append((ny,nx))
            if len(nxt) >= 1:
                cy, cx = nxt[0]
                visited.add((cy,cx))
                path.append((cy,cx))
            else:
                break
        if len(path) < 2: return None 
        return np.arctan2(path[0][0] - path[-1][0], path[0][1] - path[-1][1])

    connected_mask = np.zeros((h, w), dtype=np.uint8)
    used_global = set()
    stats = {'dist': len(scored_pairs), 'connected': 0, 'angle_fail': 0}

    for dist, i, j in scored_pairs:
        if i in used_global or j in used_global: 
            continue
        
        p1, p2 = endpoints[i], endpoints[j]
        gamma = np.arctan2(p2[0]-p1[0], p2[1]-p1[1])
        
        a1 = get_tangent_along(p1)
        a2 = get_tangent_along(p2)
        
        if a1 is not None:
            if _angle_diff(a1, gamma) > angle_tol:
                stats['angle_fail'] += 1
                continue
        
        used_global.add(i)
        used_global.add(j)
        cv2.line(connected_mask, (p1[1], p1[0]), (p2[1], p2[0]), 255, 1)
        stats['connected'] += 1

    if diagnostic:
        logger.info(f"Найдено эндпоинтов: {len(endpoints)}")
        logger.info(f"Пары в радиусе: {stats['dist']} | Склеилось: {stats['connected']} | Отсев по углу: {stats['angle_fail']}")

    final = np.logical_or(skelet > 0, connected_mask > 0)
    
    if debug_path:
        dbg = np.zeros((h, w, 3), dtype=np.uint8)
        dbg[skelet == 1] = [255, 255, 255]
        dbg[connected_mask > 0] = [0, 255, 0]
        for ey, ex in endpoints:
            cv2.circle(dbg, (ex, ey), 1, (0, 255, 255), -1)
        cv2.imwrite(debug_path, cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR))
        
    return final