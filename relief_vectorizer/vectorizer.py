from pathlib import Path
import cv2
import numpy as np
import geopandas as gpd
from scipy.ndimage import label
from shapely import simplify
from shapely.ops import linemerge
from shapely.geometry import LineString
from skimage.morphology import skeletonize

from utils import _read_tfw, _trace_component, logger, cleanup_junctions
from garbage_collector import remove_bergstriches, remove_labels
from fill_gaps import fill_gaps
from config import LabelsConfig, BergstrichesConfig, GapsConfig, VectorizerConfig

def save_to_shp(
    skeleton: np.ndarray,
    tfw_path: str,
    output_shp: str,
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

    valid_lines = []

    for i in range(1, n_comp + 1):
        pts = np.argwhere(labeled == i)
        n = len(pts)
        if n < 2:
            continue

        pts_set = set(map(tuple, pts))

        paths = _trace_component(pts_set)

        comp_lines = []
        for path in paths:
            if len(path) < 2:
                continue

            geo_pts = [geo_cache[pt] for pt in path]
            line = LineString(geo_pts)

            simplified = simplify(line, tolerance=VectorizerConfig.simplify_tolerance)

            if simplified.geom_type == 'LineString' and len(simplified.coords) >= 2:
                comp_lines.append(simplified)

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
    gdf.to_file(output_shp, driver='ESRI Shapefile', engine='fiona')
    logger.info(f"Векторизовано {len(valid_lines)} линий → {output_shp}")
    return gdf

def process_relief(
    image_path: str,
    tfw_path: str = "",
    output_path: str = "result.shp",
    labels_cfg: LabelsConfig = None,
    berg_cfg: BergstrichesConfig = None,
    gaps_cfg: GapsConfig = None,
    vec_cfg: VectorizerConfig = None,
):
    labels_cfg = labels_cfg or LabelsConfig()
    berg_cfg = berg_cfg or BergstrichesConfig()
    gaps_cfg = gaps_cfg or GapsConfig()
    vec_cfg = vec_cfg or VectorizerConfig()

    if not tfw_path:
        base = Path(image_path).with_suffix("")
        candidates = [f"{base}.tfw", f"{base}.TFW"]
        tfw_path = next((c for c in candidates if Path(c).exists()), "")

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
    binary = binary == 0

    contours_with_bergstriches = remove_labels(binary, config=labels_cfg)
    skelet = skeletonize(contours_with_bergstriches)
    contours = remove_bergstriches(skeleton=skelet, config=berg_cfg)
    result = fill_gaps(contours, config=gaps_cfg)
    pruning = cleanup_junctions(result)

    logger.info(f"1. binary: {np.sum(binary)} foreground pixels")
    logger.info(f"2. after remove_labels: {np.sum(contours_with_bergstriches)}")
    logger.info(f"3. skeleton: {np.sum(skelet)}")
    logger.info(f"4. after remove_bergstriches: {np.sum(contours)}")

    cv2.imwrite("result.png", (result * 255).astype(np.uint8))
    shape = save_to_shp(pruning, tfw_path, output_path, crs=vec_cfg.crs)
    return shape
