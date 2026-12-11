"""FastAPI application for field-polygon tree counting and satellite monitoring."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from shapely.geometry import mapping
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform

from app.config import BASE_DIR, Settings, get_settings
from app.geojson_utils import extract_features_from_geojson, extract_features_from_upload
from app.inference import PolygonPrediction, TreeDetectorService, _TO_3857
from app.monitoring import MonitorService
from app.monitoring.routes import router as monitor_router
from app.schemas import (
    HealthResponse,
    HeatmapOverlay,
    PlotPrediction,
    PredictRequest,
    PredictResponse,
)
from app.sse import stream_worker_response


def _build_response(
    items_4326: list[tuple[BaseGeometry, dict[str, Any]]],
    predictions: list[PolygonPrediction],
    params_used: dict[str, Any],
) -> PredictResponse:
    plots: list[PlotPrediction] = []
    polygon_features: list[dict[str, Any]] = []
    tree_features: list[dict[str, Any]] = []
    total_trees = 0

    for (geom_4326, props), pred in zip(items_4326, predictions):
        total_trees += pred.tree_count
        heatmap_obj = None
        if pred.heatmap_base64 is not None and pred.heatmap_bounds_4326 is not None:
            heatmap_obj = HeatmapOverlay(
                image_base64=pred.heatmap_base64,
                bounds_4326=pred.heatmap_bounds_4326,
                width=pred.heatmap_width or 0,
                height=pred.heatmap_height or 0,
            )

        plots.append(
            PlotPrediction(
                poly_id=pred.poly_id,
                tree_count=pred.tree_count,
                properties=props,
                heatmap=heatmap_obj,
            )
        )

        polygon_features.append(
            {
                "type": "Feature",
                "properties": {**props, "poly_id": pred.poly_id, "tree_count": pred.tree_count},
                "geometry": mapping(geom_4326),
            }
        )

        for lon, lat, score in pred.trees_4326:
            tree_features.append(
                {
                    "type": "Feature",
                    "properties": {"poly_id": pred.poly_id, "score": round(score, 5)},
                    "geometry": {"type": "Point", "coordinates": [lon, lat]},
                }
            )

    return PredictResponse(
        total_tree_count=total_trees,
        params_used=params_used,
        plots=plots,
        polygons={"type": "FeatureCollection", "features": polygon_features},
        trees={"type": "FeatureCollection", "features": tree_features},
    )


def _resolve_params(
    service: TreeDetectorService,
    zoom: int | None,
    threshold: float | None,
    min_dist_m: float | None,
    min_dist_px: int | None,
    buffer_m: float | None,
    include_heatmap: bool,
    heatmap_max_dim: int | None,
) -> tuple[int, float, float, int, dict[str, Any]]:
    resolved_zoom = zoom if zoom is not None else service.default_zoom()
    resolved_thr = threshold if threshold is not None else service.default_threshold()
    resolved_buf = buffer_m if buffer_m is not None else service.settings.buffer_m
    resolved_max_dim = heatmap_max_dim if heatmap_max_dim is not None else service.settings.heatmap_max_dim

    params_used: dict[str, Any] = {
        "device": service.device,
        "zoom": resolved_zoom,
        "threshold": resolved_thr,
        "tile_size": service.default_tile_size(),
        "overlap": service.settings.overlap,
        "buffer_m": resolved_buf,
        "include_heatmap": include_heatmap,
        "heatmap_max_dim": resolved_max_dim,
    }
    if min_dist_px is not None:
        params_used["min_dist_px"] = min_dist_px
    elif min_dist_m is not None:
        params_used["min_dist_m"] = min_dist_m
    elif "min_dist" in service.meta:
        params_used["min_dist_px"] = int(service.meta["min_dist"])
    else:
        params_used["min_dist_m"] = service.settings.default_min_dist_m

    return resolved_zoom, resolved_thr, resolved_buf, resolved_max_dim, params_used


def _parse_predict_payload(
    payload: dict[str, Any],
    zoom: int | None,
    threshold: float | None,
    min_dist_m: float | None,
    min_dist_px: int | None,
    buffer_m: float | None,
    include_heatmap: bool | None,
    heatmap_max_dim: int | None,
) -> tuple[list[tuple[BaseGeometry, dict[str, Any]]], dict[str, Any]]:
    if "geojson" in payload:
        try:
            req_obj = PredictRequest.model_validate(payload)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        geojson_dict = req_obj.geojson
        opts = {
            "zoom": zoom if zoom is not None else req_obj.zoom,
            "threshold": threshold if threshold is not None else req_obj.threshold,
            "min_dist_m": min_dist_m if min_dist_m is not None else req_obj.min_dist_m,
            "min_dist_px": min_dist_px if min_dist_px is not None else req_obj.min_dist_px,
            "buffer_m": buffer_m if buffer_m is not None else (req_obj.buffer_m if "buffer_m" in req_obj.model_fields_set else None),
            "include_heatmap": include_heatmap if include_heatmap is not None else req_obj.include_heatmap,
            "heatmap_max_dim": heatmap_max_dim if heatmap_max_dim is not None else (req_obj.heatmap_max_dim if "heatmap_max_dim" in req_obj.model_fields_set else None),
        }
    else:
        geojson_dict = payload
        opts = {
            "zoom": zoom,
            "threshold": threshold,
            "min_dist_m": min_dist_m,
            "min_dist_px": min_dist_px,
            "buffer_m": buffer_m,
            "include_heatmap": True if include_heatmap is None else include_heatmap,
            "heatmap_max_dim": heatmap_max_dim,
        }

    return extract_features_from_geojson(geojson_dict), opts


def _ensure_service_ready(service: TreeDetectorService) -> None:
    if not service.is_ready:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model checkpoint is not loaded ({service.load_error}). "
                f"Place best.pt at '{service.settings.ckpt_path}' and call POST /reload or restart the server."
            ),
        )


def _run_prediction(
    service: TreeDetectorService,
    items_4326: list[tuple[BaseGeometry, dict[str, Any]]],
    zoom: int | None = None,
    threshold: float | None = None,
    min_dist_m: float | None = None,
    min_dist_px: int | None = None,
    buffer_m: float | None = None,
    include_heatmap: bool = True,
    heatmap_max_dim: int | None = None,
) -> PredictResponse:
    _ensure_service_ready(service)

    geoms_3857 = [shapely_transform(_TO_3857.transform, geom) for geom, _ in items_4326]
    centres_lat = [float(geom.centroid.y) for geom, _ in items_4326]
    resolved_zoom, resolved_thr, resolved_buf, resolved_max_dim, params_used = _resolve_params(
        service, zoom, threshold, min_dist_m, min_dist_px, buffer_m, include_heatmap, heatmap_max_dim
    )

    try:
        preds = service.predict_polygons(
            geoms_3857=geoms_3857,
            centres_lat=centres_lat,
            zoom=resolved_zoom,
            threshold=resolved_thr,
            min_dist_m=min_dist_m,
            min_dist_px=min_dist_px,
            buffer_m=resolved_buf,
            include_heatmap=include_heatmap,
            heatmap_max_dim=resolved_max_dim,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return _build_response(items_4326, preds, params_used)


def _stream_prediction_response(
    service: TreeDetectorService,
    items_4326: list[tuple[BaseGeometry, dict[str, Any]]],
    zoom: int | None = None,
    threshold: float | None = None,
    min_dist_m: float | None = None,
    min_dist_px: int | None = None,
    buffer_m: float | None = None,
    include_heatmap: bool = True,
    heatmap_max_dim: int | None = None,
) -> StreamingResponse:
    _ensure_service_ready(service)

    geoms_3857 = [shapely_transform(_TO_3857.transform, geom) for geom, _ in items_4326]
    centres_lat = [float(geom.centroid.y) for geom, _ in items_4326]
    resolved_zoom, resolved_thr, resolved_buf, resolved_max_dim, params_used = _resolve_params(
        service, zoom, threshold, min_dist_m, min_dist_px, buffer_m, include_heatmap, heatmap_max_dim
    )

    def worker(emit):
        preds = service.predict_polygons(
            geoms_3857=geoms_3857,
            centres_lat=centres_lat,
            zoom=resolved_zoom,
            threshold=resolved_thr,
            min_dist_m=min_dist_m,
            min_dist_px=min_dist_px,
            buffer_m=resolved_buf,
            include_heatmap=include_heatmap,
            heatmap_max_dim=resolved_max_dim,
            progress_cb=emit,
        )
        return _build_response(items_4326, preds, params_used).model_dump()

    return stream_worker_response(worker)


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI app instance."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = TreeDetectorService(resolved_settings)
        app.state.monitor = MonitorService(resolved_settings)
        yield
        app.state.service.session.close()
        app.state.monitor.close()

    app = FastAPI(
        title="Tree Detection & Field Monitoring API",
        description="Counts trees inside field polygons and monitors canopy health via Planetary Computer & CHIRPS.",
        version="0.2.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health", response_model=HealthResponse)
    def health(request: Request) -> HealthResponse:
        service: TreeDetectorService = request.app.state.service
        return HealthResponse(
            status="ok" if service.is_ready else "waiting_for_checkpoint",
            model_loaded=service.is_ready,
            ckpt_path=service.settings.ckpt_path,
            device=service.device,
            load_error=service.load_error,
            model_meta=service.meta,
            tile_cache_entries=len(service.tile_cache),
        )

    @app.post("/reload", response_model=HealthResponse)
    def reload_checkpoint(request: Request) -> HealthResponse:
        service: TreeDetectorService = request.app.state.service
        service.reload_model()
        if not service.is_ready:
            raise HTTPException(status_code=404, detail=service.load_error or "Checkpoint failed to load.")
        return HealthResponse(
            status="ok",
            model_loaded=True,
            ckpt_path=service.settings.ckpt_path,
            device=service.device,
            load_error=None,
            model_meta=service.meta,
            tile_cache_entries=len(service.tile_cache),
        )

    @app.post("/predict", response_model=PredictResponse)
    def predict(
        request: Request,
        payload: dict[str, Any] = Body(...),
        zoom: int | None = Query(default=None, ge=1, le=22),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
        min_dist_m: float | None = Query(default=None, gt=0.0),
        min_dist_px: int | None = Query(default=None, ge=1),
        buffer_m: float | None = Query(default=None, ge=0.0, le=200.0),
        include_heatmap: bool | None = Query(default=None),
        heatmap_max_dim: int | None = Query(default=None, ge=32, le=4096),
    ) -> PredictResponse:
        service: TreeDetectorService = request.app.state.service
        items_4326, opts = _parse_predict_payload(
            payload, zoom, threshold, min_dist_m, min_dist_px, buffer_m, include_heatmap, heatmap_max_dim
        )
        return _run_prediction(service, items_4326, **opts)

    @app.post("/predict/stream")
    async def predict_stream(
        request: Request,
        payload: dict[str, Any] = Body(...),
        zoom: int | None = Query(default=None, ge=1, le=22),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
        min_dist_m: float | None = Query(default=None, gt=0.0),
        min_dist_px: int | None = Query(default=None, ge=1),
        buffer_m: float | None = Query(default=None, ge=0.0, le=200.0),
        include_heatmap: bool | None = Query(default=None),
        heatmap_max_dim: int | None = Query(default=None, ge=32, le=4096),
    ) -> StreamingResponse:
        service: TreeDetectorService = request.app.state.service
        items_4326, opts = _parse_predict_payload(
            payload, zoom, threshold, min_dist_m, min_dist_px, buffer_m, include_heatmap, heatmap_max_dim
        )
        return _stream_prediction_response(service, items_4326, **opts)

    @app.post("/predict/upload", response_model=PredictResponse)
    async def predict_upload(
        request: Request,
        file: UploadFile = File(...),
        zoom: int | None = Query(default=None, ge=1, le=22),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
        min_dist_m: float | None = Query(default=None, gt=0.0),
        min_dist_px: int | None = Query(default=None, ge=1),
        buffer_m: float = Query(default=25.0, ge=0.0, le=200.0),
        include_heatmap: bool = Query(default=True),
        heatmap_max_dim: int = Query(default=1024, ge=32, le=4096),
    ) -> PredictResponse:
        service: TreeDetectorService = request.app.state.service
        items_4326 = extract_features_from_upload(await file.read())
        return _run_prediction(
            service, items_4326, zoom=zoom, threshold=threshold, min_dist_m=min_dist_m,
            min_dist_px=min_dist_px, buffer_m=buffer_m, include_heatmap=include_heatmap,
            heatmap_max_dim=heatmap_max_dim,
        )

    @app.post("/predict/upload/stream")
    async def predict_upload_stream(
        request: Request,
        file: UploadFile = File(...),
        zoom: int | None = Query(default=None, ge=1, le=22),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
        min_dist_m: float | None = Query(default=None, gt=0.0),
        min_dist_px: int | None = Query(default=None, ge=1),
        buffer_m: float = Query(default=25.0, ge=0.0, le=200.0),
        include_heatmap: bool = Query(default=True),
        heatmap_max_dim: int = Query(default=1024, ge=32, le=4096),
    ) -> StreamingResponse:
        service: TreeDetectorService = request.app.state.service
        items_4326 = extract_features_from_upload(await file.read())
        return _stream_prediction_response(
            service, items_4326, zoom=zoom, threshold=threshold, min_dist_m=min_dist_m,
            min_dist_px=min_dist_px, buffer_m=buffer_m, include_heatmap=include_heatmap,
            heatmap_max_dim=heatmap_max_dim,
        )

    app.include_router(monitor_router)

    ui_dir = BASE_DIR / "ui"
    if ui_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="ui")

    return app


app = create_app()
