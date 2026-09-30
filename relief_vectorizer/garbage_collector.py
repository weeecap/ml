import cv2
import numpy as np 
from scipy.ndimage import convolve

from config import logger, BergstrichesConfig, LabelsConfig

def remove_labels(binary, config:LabelsConfig = LabelsConfig()) -> np.ndarray:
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
        if not (config.min_ff <= form_factor <= config.max_ff):
            continue  
            
        rect = cv2.minAreaRect(cnt)
        w,h = rect[1]
        if w == 0 or h == 0: continue
        aspect = max(w, h) / min(w, h)
        if aspect > config.max_aspect:
            continue

        mask[labels == i] = False
    return binary & mask


def remove_bergstriches(
    skeleton: np.ndarray,
    config: BergstrichesConfig = BergstrichesConfig(),
    debug_path: str = None
) -> np.ndarray:

    skel = skeleton.copy().astype(np.uint8)
    h, w = skel.shape
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0   
    
    changed = True
    iteration = 0
    while changed:
        changed = False
        iteration += 1
        neighbors = convolve(skel, kernel, mode='constant', cval=0)
        
        endpoints_y, endpoints_x = np.where((skel == 1) & (neighbors == 1))
        
        if len(endpoints_y) == 0:
            break
        
        removed_this_iter = 0
        for y, x in zip(endpoints_y, endpoints_x):
            if skel[y, x] == 0:
                continue
                
            path = [(y, x)]
            curr_y, curr_x = y, x
            prev_y, prev_x = -1, -1  
            
            while True:
                next_candidates = []
                for dy in [-1, 0, 1]:
                    for dx in [-1, 0, 1]:
                        if dy == 0 and dx == 0: continue
                        ny, nx = curr_y + dy, curr_x + dx
                        if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] == 1 and (ny, nx) != (prev_y, prev_x):
                            next_candidates.append((ny, nx))
                
                if len(next_candidates) != 1:
                    break
                    
                next_y, next_x = next_candidates[0]
                path.append((next_y, next_x))
                prev_y, prev_x = curr_y, curr_x
                curr_y, curr_x = next_y, next_x
                
                if len(path) > config.max_len:
                    break
            
            if len(path) <= config.max_len:
                for py, px in path:
                    skel[py, px] = 0
                removed_this_iter += 1
                changed = True
    
    initial_px = np.sum(skeleton)
    final_px = np.sum(skel)
    logger.info(f"Удалено бергштрихов: {initial_px - final_px} px")
    
    if debug_path:
        dbg = np.zeros((h, w, 3), dtype=np.uint8)
        dbg[skel > 0] = [255, 255, 255]
        cv2.imwrite(debug_path, cv2.cvtColor(dbg, cv2.COLOR_RGB2BGR))
        
    return skel