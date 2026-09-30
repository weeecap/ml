from dataclasses import dataclass, field
import logging

logger = logging.getLogger(__name__)

@dataclass
class LabelsConfig:
    max_aspect:int=7
    min_ff:float=0.15
    max_ff:float=0.60

@dataclass
class BergstrichesConfig:
    min_len:int=10
    max_len:int=30

@dataclass
class GapsConfig:
    max_gap:int=90
    angle_tol_deg:float=45

@dataclass
class VectorizerConfig:
    snap_tol:float=0.3
    len_tol:float=0.1
    simplify_tolerance:float=0.5
    crs:str = "EPSG:3857"
    driver:str = "ESRI Shapefile"
