from dataclasses import dataclass, field
import logging 

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class LabelsConfig:
    max_aspect:int = 7, 
    min_ff:float=0.15, 
    max_ff:float=0.60

@dataclass(frozen=True)
class BergstrichesConfig:
    min_len:int=10,
    max_len:int=30

@dataclass(frozen=True)
class GapsConfig:
    max_gap:int=45, 
    angle_tol:float=1.2

@dataclass(frozen=True)
class VectorizerConfig:
    snap_tol:float=0.3, 
    len_tol:float=0.1
    crs:str = "EPSG:3857"
    driver:str = "ESRI Shapefile"
