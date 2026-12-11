"""Pydantic schemas for the tree detection FastAPI backend."""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class PredictOptions(BaseModel):
    """Optional inference parameters; omitted values use checkpoint/server defaults."""

    zoom: int | None = Field(
        default=None,
        ge=1,
        le=22,
        description="Slippy map zoom level. Defaults to checkpoint zoom (18 if unset).",
    )
    threshold: float | None = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Peak probability threshold. Defaults to checkpoint threshold (0.35 if unset).",
    )
    min_dist_m: float | None = Field(
        default=None,
        gt=0.0,
        description="Minimum tree spacing in metres. Defaults to checkpoint min_dist px (or 2.5 m if unset).",
    )
    min_dist_px: int | None = Field(
        default=None,
        ge=1,
        description="Explicit minimum peak distance in pixels (overrides min_dist_m and checkpoint min_dist).",
    )
    buffer_m: float = Field(
        default=25.0,
        ge=0.0,
        le=200.0,
        description="Spatial context buffer around each polygon in metres.",
    )
    include_heatmap: bool = Field(
        default=True,
        description="Include base64 PNG heatmap overlay per polygon.",
    )
    heatmap_max_dim: int = Field(
        default=1024,
        ge=32,
        le=4096,
        description="Max width/height in pixels for encoded heatmap PNG.",
    )


class PredictRequest(PredictOptions):
    """JSON body wrapping a GeoJSON payload alongside optional inference parameters."""

    geojson: dict[str, Any] = Field(..., description="GeoJSON FeatureCollection, Feature, or Polygon/MultiPolygon geometry (EPSG:4326).")


class HeatmapOverlay(BaseModel):
    """Transparent PNG heatmap overlay aligned to WGS84 bounding box."""

    content_type: str = "image/png"
    image_base64: str
    bounds_4326: list[float] = Field(..., min_length=4, max_length=4, description="[west, south, east, north] in EPSG:4326.")
    width: int
    height: int


class PlotPrediction(BaseModel):
    """Per-polygon tree count and optional heatmap overlay."""

    poly_id: int
    tree_count: int
    properties: dict[str, Any] = Field(default_factory=dict)
    heatmap: HeatmapOverlay | None = None


class PredictResponse(BaseModel):
    """Combined prediction response with counts, GeoJSON features, and heatmap overlays."""

    total_tree_count: int
    params_used: dict[str, Any] = Field(default_factory=dict)
    plots: list[PlotPrediction]
    polygons: dict[str, Any]
    trees: dict[str, Any]


class MonitorRequest(BaseModel):
    """JSON body for multi-sensor plot monitoring."""

    geojson: dict[str, Any]
    trees: dict[str, Any] | None = Field(default=None, description="Optional GeoJSON FeatureCollection of detected trees for crown-masked indices.")
    start_date: str | None = Field(default=None, description="ISO YYYY-MM-DD start date (defaults to 6 months before end_date).")
    end_date: str | None = Field(default=None, description="ISO YYYY-MM-DD end date (defaults to today).")
    max_cloud_pct: int = Field(default=60, ge=5, le=100, description="Max STAC scene cloud cover percentage.")


class MonitorAlert(BaseModel):
    """Explainable health or anomaly alert for a monitored plot."""

    severity: str
    code: str
    title: str
    detail: str


class IndexOverlay(BaseModel):
    """Transparent spatial index PNG overlay aligned to WGS84 bounding box."""

    index_name: str
    date: str
    content_type: str = "image/png"
    image_base64: str
    bounds_4326: list[float]
    width: int
    height: int
    vmin: float
    vmax: float


class MonitorPlotResult(BaseModel):
    """Time-series, summary KPIs, alerts, and overlays for one plot."""

    poly_id: int
    properties: dict[str, Any] = Field(default_factory=dict)
    status: str
    summary: dict[str, Any]
    alerts: list[MonitorAlert]
    sentinel2: list[dict[str, Any]]
    sentinel1: list[dict[str, Any]]
    landsat: list[dict[str, Any]]
    rainfall: dict[str, Any]
    overlays: dict[str, IndexOverlay] = Field(default_factory=dict)


class MonitorResponse(BaseModel):
    """Multi-sensor monitoring response across all input polygons."""

    start_date: str
    end_date: str
    plots: list[MonitorPlotResult]
    polygons: dict[str, Any]


class HealthResponse(BaseModel):
    """Service health and model status."""

    status: str
    model_loaded: bool
    ckpt_path: str
    device: str
    load_error: str | None = None
    model_meta: dict[str, Any] = Field(default_factory=dict)
    tile_cache_entries: int = 0
