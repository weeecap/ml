import cv2 
import numpy as np
from scipy.ndimage import convolve
from scipy.spatial import cKDTree

from utils import _angle_diff, logger
from config import GapsConfig


def get_tanget(pt, skel, window_size:int=7):

    y,x = pt
    h,w = skel.shape

    y_min, y_max = max(0, y - window_size), min(h, y + window_size + 1)
    x_min, x_max = max(0, x - window_size), min(w, x + window_size + 1)

    local_roi = skel[y_min:y_max, x_min:x_max]
    coords = np.argwhere(local_roi > 0)
    
    if len(coords) < 3:
        return None
        
    coords_centered = coords - coords.mean(axis=0)
    
    _, _, vh = np.linalg.svd(coords_centered)
    dy, dx = vh[0]
    
    angle = np.arctan2(dy, dx)
    
    centroid = coords.mean(axis=0)
    local_pt = np.array([y - y_min, x - x_min]) 
    vec_to_end = local_pt - centroid
    
    if np.dot([dy, dx], vec_to_end) < 0:
        angle = np.arctan2(-dy, -dx)

    return angle 

def fill_gaps(skelet, config:GapsConfig = GapsConfig()):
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

    angle_tol = np.radians(config.angle_tol_deg)

    tree = cKDTree(endpoints)
    pairs_idx = list(tree.query_pairs(r=config.max_gap))
    
    scored_pairs = []
    for i, j in pairs_idx:
        p1, p2 = endpoints[i], endpoints[j]
        gap_vec = p2 - p1
        dist = np.linalg.norm(gap_vec)
        gamma = np.arctan2(gap_vec[0], gap_vec[1])

        a1 = get_tanget(p1, skel)
        a2 = get_tanget(p2, skel)

        if a1 is None or a2 is None:
            continue

        err1 = _angle_diff(a1, gamma)
        err2 = _angle_diff(a2, gamma + np.pi)
        
        if err1 < angle_tol and err2 < angle_tol:
            score = dist * (1 + err1 + err2)
            scored_pairs.append((score, i, j))
    
    scored_pairs.sort(key=lambda x: x[0])
    
    connected_mask = np.zeros((h, w), dtype=np.uint8)
    used_indices = set()
    
    for _, i, j in scored_pairs:
        if i in used_indices or j in used_indices:
            continue
            
        p1, p2 = endpoints[i], endpoints[j]
        used_indices.add(i)
        used_indices.add(j)
        
        cv2.line(connected_mask, (p1[1], p1[0]), (p2[1], p2[0]), 1, 1)
        
    return np.logical_or(skelet > 0, connected_mask > 0)
    