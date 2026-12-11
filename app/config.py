"""Runtime configuration for the tree detection FastAPI service."""

from dataclasses import dataclass
import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CKPT_PATH = BASE_DIR / "checkpoints" / "best.pt"
DEFAULT_TILE_URL = (
    "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/"
    "MapServer/tile/{z}/{y}/{x}?blankTile=false"
)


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
    device: str = os.getenv("TREE_DEVICE", "")
    esri_tile_url: str = os.getenv("TREE_ESRI_TILE_URL", DEFAULT_TILE_URL)
    default_zoom: int = _env_int("TREE_DEFAULT_ZOOM", 18)
    default_threshold: float = _env_float("TREE_DEFAULT_THRESHOLD", 0.35)
    default_min_dist_m: float = _env_float("TREE_DEFAULT_MIN_DIST_M", 2.5)
    tile_size: int = _env_int("TREE_TILE_SIZE", 256)
    overlap: int = _env_int("TREE_OVERLAP", 64)
    buffer_m: float = _env_float("TREE_BUFFER_M", 25.0)
    batch_size: int = _env_int("TREE_BATCH_SIZE", 16)
    max_tiles: int = _env_int("TREE_MAX_TILES", 1500)
    tile_cache_size: int = _env_int("TREE_TILE_CACHE_SIZE", 2048)
    heatmap_max_dim: int = _env_int("TREE_HEATMAP_MAX_DIM", 1024)
    request_timeout_s: float = _env_float("TREE_REQUEST_TIMEOUT_S", 30.0)


def get_settings() -> Settings:
    """Return a fresh Settings snapshot from current environment variables."""
    return Settings()
