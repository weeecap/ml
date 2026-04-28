import cv2
import numpy as np 
import geopandas as gpd
from scipy.ndimage import label
from shapely.ops import linemerge
from shapely.geometry import LineString
from skimage.morphology import skeletonize

from utils import _read_tfw, _trace_component, logger
from garbage_collector import remove_bergstriches, remove_labels
from fill_gaps import fill_gaps

def save_to_shp(
    skeleton: np.ndarray, 
    tfw_path: str, 
    output_shp: str, 
    min_len_m: float = 2.0, 
    crs: str = "EPSG:3857"
) -> gpd.GeoDataFrame:
    
    A, D, B, E, C, F = _read_tfw(tfw_path)
    skel = skeleton.astype(np.uint8)
    
    if np.sum(skel) == 0:
        logger.warning("Empty skeletin. Returning empty GPD")
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    labeled, n_comp = label(skel, structure=np.ones((3, 3), dtype=int))
    if n_comp == 0:
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    ys, xs = np.where(skel > 0)
    geo_cache = {(y, x): (A * x + B * y + C, D * x + E * y + F) for y, x in zip(ys, xs)}
    
    dirs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    valid_lines = []

    for i in range(1, n_comp + 1):
        pts = np.argwhere(labeled == i)
        n = len(pts)
        if n < 2:
            continue  
            
        pts_set = set(map(tuple, pts))
        start_pt = tuple(pts[0])

        paths = _trace_component(pts_set, dirs, start_pt)
        
        comp_lines = []
        for path in paths:
            if len(path) < 2:
                continue
                
            geo_pts = [geo_cache[pt] for pt in path]
            comp_lines.append(LineString(geo_pts))

        if not comp_lines:
            continue
        
        merged = linemerge(comp_lines)
        if merged.geom_type == 'MultiLineString':
            valid_lines.extend(merged.geoms)

        else:
            valid_lines.append(merged)

    if not valid_lines:
        logger.info("No valid lines")
        return gpd.GeoDataFrame(geometry=[], crs=crs)

    gdf = gpd.GeoDataFrame({'geometry': valid_lines}, crs=crs)
    gdf.to_file(output_shp, driver='ESRI Shapefile')
    logger.info(f"Векторизовано {len(valid_lines)} линий → {output_shp}")
    return gdf

def process_relief(image_path:str):
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
    binary = binary == 0 
    tfw_path = 'test.tfw'

    contours_with_bergstriches = remove_labels(binary)

    skelet = skeletonize(contours_with_bergstriches)
    logger.info("Thickness artifacts:", np.sum(skelet - cv2.ximgproc.thinning(skelet.astype(np.uint8))))
    contours = remove_bergstriches(skeleton=skelet)
    result = fill_gaps(
        contours, 
        max_gap=45, angle_tol=999
    )
    logger.info(f"1. binary: {np.sum(binary)} foreground pixels")
    logger.info(f"2. after remove_labels: {np.sum(contours_with_bergstriches)}")
    logger.info(f"3. skeleton: {np.sum(skelet)}")
    logger.info(f"4. after remove_bergstriches: {np.sum(contours)}")
    cv2.imwrite("result.png", (result * 255).astype(np.uint8))
    shape = save_to_shp(result, tfw_path, 'result_v2.shp')
    return shape

print(process_relief('test.tif'))