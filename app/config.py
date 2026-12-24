"""Runtime configuration for the tree detection FastAPI service."""

from dataclasses import dataclass
import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_PATH = BASE_DIR / "checkpoints" / "best.pt"
DEFAULT_CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
DEFAULT_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/"
    "MapServer/tile/{z}/{y}/{x}?blankTile=false"
)


DEFAULT_PC_STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
DEFAULT_CLIMATESERV_URL = "https://climateserv.servirglobal.net/api"
DEFAULT_OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    return int(val) if val is not None and val != "" else default


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    return float(val) if val is not None and val != "" else default


@dataclass(frozen=True)
class Settings:
    """Server and inference configuration loaded from environment variables."""

    ckpt_path: str = os.getenv("TREE_MODEL_CKPT", str(DEFAULT_CKPT_PATH))
    checkpoints_dir: str = os.getenv("TREE_CHECKPOINTS_DIR", str(DEFAULT_CHECKPOINTS_DIR))
    default_model: str = os.getenv("TREE_DEFAULT_MODEL", "")
    device: str = os.getenv("TREE_DEVICE", "")
    esri_tile_url: str = os.getenv("TREE_ESRI_TILE_URL", DEFAULT_TILE_URL)
    default_zoom: int = _env_int("TREE_DEFAULT_ZOOM", 18)
    default_threshold: float = _env_float("TREE_DEFAULT_THRESHOLD", 0.35)
    default_min_dist_m: float = _env_float("TREE_DEFAULT_MIN_DIST_M", 2.5)
    default_gsd: float = _env_float("TREE_DEFAULT_GSD", 0.30)
    default_max_pixels: int = _env_int("TREE_MAX_PIXELS", 12_000_000)
    tile_size: int = _env_int("TREE_TILE_SIZE", 256)
    overlap: int = _env_int("TREE_OVERLAP", 64)
    buffer_m: float = _env_float("TREE_BUFFER_M", 25.0)
    batch_size: int = _env_int("TREE_BATCH_SIZE", 16)
    max_tiles: int = _env_int("TREE_MAX_TILES", 1500)
    tile_cache_size: int = _env_int("TREE_TILE_CACHE_SIZE", 2048)
    heatmap_max_dim: int = _env_int("TREE_HEATMAP_MAX_DIM", 1024)
    request_timeout_s: float = _env_float("TREE_REQUEST_TIMEOUT_S", 30.0)
    pc_stac_url: str = os.getenv("PC_STAC_URL", DEFAULT_PC_STAC_URL)
    climateserv_url: str = os.getenv("CLIMATESERV_URL", DEFAULT_CLIMATESERV_URL)
    open_meteo_url: str = os.getenv("OPEN_METEO_URL", DEFAULT_OPEN_METEO_URL)
    monitor_default_days: int = _env_int("MONITOR_DEFAULT_DAYS", 180)
    monitor_max_s2_scenes: int = _env_int("MONITOR_MAX_S2_SCENES", 24)
    monitor_max_s1_scenes: int = _env_int("MONITOR_MAX_S1_SCENES", 24)
    monitor_max_landsat_scenes: int = _env_int("MONITOR_MAX_LANDSAT_SCENES", 12)
    monitor_overlay_max_dim: int = _env_int("MONITOR_OVERLAY_MAX_DIM", 512)


def get_settings() -> Settings:
    """Return a fresh Settings snapshot from current environment variables."""
    return Settings()
