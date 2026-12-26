"""FastAPI application for field-polygon tree crown detection and satellite monitoring."""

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

from app.config import BASE_DIR, Settings, get_settings
from app.geojson_utils import extract_features_from_geojson, extract_features_from_upload
from app.inference import PolygonPrediction, TreeDetectorService
from app.model_manager import ModelManager
from app.monitoring import MonitorService
from app.monitoring.routes import router as monitor_router
from app.schemas import (
    HealthResponse,
    HeatmapOverlay,
    ModelsListResponse,
    PlotPrediction,
    PredictRequest,
    PredictResponse,
)
from app.sse import stream_worker_response


def _build_response(
    model_name: str,
    model_type: str,
    items_4326: list[tuple[BaseGeometry, dict[str, Any]]],
    predictions: list[PolygonPrediction],
    params_used: dict[str, Any],
) -> PredictResponse:
    plots: list[PlotPrediction] = []
    polygon_features: list[dict[str, Any]] = []
    tree_features: list[dict[str, Any]] = []
    crown_features: list[dict[str, Any]] = []
    total_trees = 0
    all_radii: list[float] = []
    total_crown_area = 0.0
    tree_id = 1

    for (geom_4326, props), pred in zip(items_4326, predictions):
        total_trees += pred.tree_count
        if pred.total_crown_area_m2 is not None:
            total_crown_area += pred.total_crown_area_m2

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
                mean_radius_m=pred.mean_radius_m,
                mean_diameter_m=pred.mean_diameter_m,
                total_crown_area_m2=pred.total_crown_area_m2,
                imagery_date=pred.imagery_date,
                imagery_resolution_m=pred.imagery_resolution_m,
                imagery_source=pred.imagery_source,
                imagery_sensor=pred.imagery_sensor,
                max_map_level=pred.max_map_level,
                properties=props,
                heatmap=heatmap_obj,
            )
        )

        poly_props = {**props, "poly_id": pred.poly_id, "tree_count": pred.tree_count}
        if model_type == "crown":
            poly_props["mean_radius_m"] = pred.mean_radius_m
            poly_props["mean_diameter_m"] = pred.mean_diameter_m
            poly_props["total_crown_area_m2"] = pred.total_crown_area_m2
        for k in ("imagery_date", "imagery_resolution_m", "imagery_source", "imagery_sensor", "max_map_level"):
            val = getattr(pred, k)
            if val is not None:
                poly_props[k] = val
        polygon_features.append(
            {"type": "Feature", "properties": poly_props, "geometry": mapping(geom_4326)}
        )

        for det in pred.detections:
            t_props: dict[str, Any] = {
                "tree_id": tree_id,
                "poly_id": pred.poly_id,
                "score": det["score"],
            }
            if "radius_m" in det:
                t_props["radius_m"] = det["radius_m"]
                t_props["diameter_m"] = det["diameter_m"]
                t_props["area_m2"] = det["area_m2"]
                all_radii.append(float(det["radius_m"]))

            tree_features.append(
                {
                    "type": "Feature",
                    "properties": t_props,
                    "geometry": {"type": "Point", "coordinates": [det["lon"], det["lat"]]},
                }
            )
            if "crown_geojson" in det:
                crown_features.append(
                    {
                        "type": "Feature",
                        "properties": dict(t_props),
                        "geometry": det["crown_geojson"],
                    }
                )
            tree_id += 1

    mean_r = round(sum(all_radii) / len(all_radii), 3) if all_radii else None
    mean_d = round(2.0 * mean_r, 3) if mean_r is not None else None
    area_out = round(total_crown_area, 2) if model_type == "crown" else None

    return PredictResponse(
        model_name=model_name,
        model_type=model_type,
        total_tree_count=total_trees,
        total_crown_area_m2=area_out,
        mean_radius_m=mean_r,
        mean_diameter_m=mean_d,
        params_used=params_used,
        plots=plots,
        polygons={"type": "FeatureCollection", "features": polygon_features},
        trees={"type": "FeatureCollection", "features": tree_features},
        crowns={"type": "FeatureCollection", "features": crown_features},
    )


def _resolve_params(
    service: TreeDetectorService,
    zoom: int | None,
    threshold: float | None,
    min_dist_m: float | None,
    min_dist_px: int | None,
    gsd: float | None,
    buffer_m: float | None,
    include_heatmap: bool,
    include_crowns: bool,
    heatmap_max_dim: int | None,
) -> tuple[int, float, float | None, float, int, dict[str, Any]]:
    resolved_zoom = zoom if zoom is not None else service.default_zoom()
    resolved_thr = threshold if threshold is not None else service.default_threshold()
    resolved_buf = buffer_m if buffer_m is not None else service.settings.buffer_m
    resolved_max_dim = heatmap_max_dim if heatmap_max_dim is not None else service.settings.heatmap_max_dim
    tile_size = service.default_tile_size()

    model_type = service.model_type or "dot"
    resolved_gsd: float | None = None
    params_used: dict[str, Any] = {
        "model_name": service.model_name,
        "model_type": model_type,
        "device": service.device,
        "zoom": resolved_zoom,
        "threshold": resolved_thr,
        "tile_size": tile_size,
        "buffer_m": resolved_buf,
        "include_heatmap": include_heatmap,
        "heatmap_max_dim": resolved_max_dim,
    }

    if model_type == "crown":
        resolved_gsd = gsd if gsd is not None else service.default_gsd()
        eff_md_m = (
            float(min_dist_m)
            if min_dist_m is not None
            else float(min_dist_px) * resolved_gsd
            if min_dist_px is not None
            else service.default_min_dist_m()
        )
        params_used.update(
            {
                "gsd": resolved_gsd,
                "r0": service.default_r0(),
                "overlap": tile_size // 2,
                "min_dist_m": eff_md_m,
                "include_crowns": include_crowns,
            }
        )
    else:
        params_used["overlap"] = service.settings.overlap
        if min_dist_px is not None:
            params_used["min_dist_px"] = min_dist_px
        elif min_dist_m is not None:
            params_used["min_dist_m"] = min_dist_m
        elif "min_dist" in service.meta:
            params_used["min_dist_px"] = int(service.meta["min_dist"])
        else:
            params_used["min_dist_m"] = service.settings.default_min_dist_m

    return resolved_zoom, resolved_thr, resolved_gsd, resolved_buf, resolved_max_dim, params_used


def _parse_predict_payload(
    payload: dict[str, Any],
    model: str | None,
    zoom: int | None,
    threshold: float | None,
    min_dist_m: float | None,
    min_dist_px: int | None,
    gsd: float | None,
    buffer_m: float | None,
    include_heatmap: bool | None,
    include_crowns: bool | None,
    heatmap_max_dim: int | None,
) -> tuple[list[tuple[BaseGeometry, dict[str, Any]]], str | None, dict[str, Any]]:
    if "geojson" in payload:
        try:
            req_obj = PredictRequest.model_validate(payload)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc
        geojson_dict = req_obj.geojson
        selected_model = model if model is not None else req_obj.model
        opts = {
            "zoom": zoom if zoom is not None else req_obj.zoom,
            "threshold": threshold if threshold is not None else req_obj.threshold,
            "min_dist_m": min_dist_m if min_dist_m is not None else req_obj.min_dist_m,
            "min_dist_px": min_dist_px if min_dist_px is not None else req_obj.min_dist_px,
            "gsd": gsd if gsd is not None else req_obj.gsd,
            "buffer_m": buffer_m if buffer_m is not None else (req_obj.buffer_m if "buffer_m" in req_obj.model_fields_set else None),
            "include_heatmap": include_heatmap if include_heatmap is not None else req_obj.include_heatmap,
            "include_crowns": include_crowns if include_crowns is not None else req_obj.include_crowns,
            "heatmap_max_dim": heatmap_max_dim if heatmap_max_dim is not None else (req_obj.heatmap_max_dim if "heatmap_max_dim" in req_obj.model_fields_set else None),
        }
    else:
        geojson_dict = payload
        selected_model = model
        opts = {
            "zoom": zoom,
            "threshold": threshold,
            "min_dist_m": min_dist_m,
            "min_dist_px": min_dist_px,
            "gsd": gsd,
            "buffer_m": buffer_m,
            "include_heatmap": True if include_heatmap is None else include_heatmap,
            "include_crowns": True if include_crowns is None else include_crowns,
            "heatmap_max_dim": heatmap_max_dim,
        }

    return extract_features_from_geojson(geojson_dict), selected_model, opts


def _resolve_model_service(manager: ModelManager, model_name: str | None) -> TreeDetectorService:
    try:
        _, svc = manager.resolve_service(model_name)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"{exc} Place your checkpoint in '{manager.settings.checkpoints_dir}' and call POST /reload.",
        ) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    _ensure_service_ready(svc)
    return svc


def _ensure_service_ready(service: TreeDetectorService) -> None:
    if not service.is_ready:
        raise HTTPException(
            status_code=503,
            detail=(
                f"Model '{service.model_name}' is not loaded ({service.load_error}). "
                f"Place checkpoint at '{service.ckpt_path}' and call POST /reload or restart the server."
            ),
        )


def _run_prediction(
    service: TreeDetectorService,
    items_4326: list[tuple[BaseGeometry, dict[str, Any]]],
    zoom: int | None = None,
    threshold: float | None = None,
    min_dist_m: float | None = None,
    min_dist_px: int | None = None,
    gsd: float | None = None,
    buffer_m: float | None = None,
    include_heatmap: bool = True,
    include_crowns: bool = True,
    heatmap_max_dim: int | None = None,
) -> PredictResponse:
    _ensure_service_ready(service)
    resolved_zoom, resolved_thr, resolved_gsd, resolved_buf, resolved_max_dim, params_used = _resolve_params(
        service, zoom, threshold, min_dist_m, min_dist_px, gsd, buffer_m, include_heatmap, include_crowns, heatmap_max_dim
    )

    try:
        preds = service.predict_polygons(
            geoms_4326=[g for g, _ in items_4326],
            zoom=resolved_zoom,
            threshold=resolved_thr,
            min_dist_m=min_dist_m,
            min_dist_px=min_dist_px,
            gsd=resolved_gsd,
            buffer_m=resolved_buf,
            include_heatmap=include_heatmap,
            include_crowns=include_crowns,
            heatmap_max_dim=resolved_max_dim,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return _build_response(service.model_name, service.model_type or "dot", items_4326, preds, params_used)


def _stream_prediction_response(
    service: TreeDetectorService,
    items_4326: list[tuple[BaseGeometry, dict[str, Any]]],
    zoom: int | None = None,
    threshold: float | None = None,
    min_dist_m: float | None = None,
    min_dist_px: int | None = None,
    gsd: float | None = None,
    buffer_m: float | None = None,
    include_heatmap: bool = True,
    include_crowns: bool = True,
    heatmap_max_dim: int | None = None,
) -> StreamingResponse:
    _ensure_service_ready(service)
    resolved_zoom, resolved_thr, resolved_gsd, resolved_buf, resolved_max_dim, params_used = _resolve_params(
        service, zoom, threshold, min_dist_m, min_dist_px, gsd, buffer_m, include_heatmap, include_crowns, heatmap_max_dim
    )
    active_name = service.model_name
    active_type = service.model_type or "dot"

    def worker(emit):
        preds = service.predict_polygons(
            geoms_4326=[g for g, _ in items_4326],
            zoom=resolved_zoom,
            threshold=resolved_thr,
            min_dist_m=min_dist_m,
            min_dist_px=min_dist_px,
            gsd=resolved_gsd,
            buffer_m=resolved_buf,
            include_heatmap=include_heatmap,
            include_crowns=include_crowns,
            heatmap_max_dim=resolved_max_dim,
            progress_cb=emit,
        )
        return _build_response(active_name, active_type, items_4326, preds, params_used).model_dump()

    return stream_worker_response(worker)


def _health_payload(manager: ModelManager) -> HealthResponse:
    svc = manager.get_default_service()
    available = sorted(manager.services.keys())
    if svc is None:
        return HealthResponse(
            status="waiting_for_checkpoint",
            model_loaded=False,
            model_name=None,
            model_type=None,
            available_models=available,
            ckpt_path=manager.settings.ckpt_path,
            device=manager.device,
            load_error=f"No checkpoints found in {manager.settings.checkpoints_dir} or {manager.settings.ckpt_path}",
            model_meta={},
            tile_cache_entries=len(manager.tile_cache),
        )
    return HealthResponse(
        status="ok" if svc.is_ready else "waiting_for_checkpoint",
        model_loaded=svc.is_ready,
        model_name=svc.model_name,
        model_type=svc.model_type,
        available_models=available,
        ckpt_path=svc.ckpt_path,
        device=svc.device,
        load_error=svc.load_error,
        model_meta=svc.meta,
        tile_cache_entries=len(manager.tile_cache),
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI app instance."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        manager = ModelManager(resolved_settings)
        app.state.models = manager
        app.state.service = manager.get_default_service()
        app.state.monitor = MonitorService(resolved_settings)
        yield
        manager.close()
        app.state.monitor.close()

    app = FastAPI(
        title="Tree Crown Detection & Field Monitoring API",
        description="Detects tree centres/crowns inside field polygons and monitors canopy health via Planetary Computer & CHIRPS.",
        version="0.3.0",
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
        return _health_payload(request.app.state.models)

    @app.get("/models", response_model=ModelsListResponse)
    def list_models(request: Request) -> ModelsListResponse:
        manager: ModelManager = request.app.state.models
        return ModelsListResponse(default_model=manager.default_name, models=manager.list_models())

    @app.post("/reload", response_model=HealthResponse)
    def reload_checkpoint(request: Request) -> HealthResponse:
        manager: ModelManager = request.app.state.models
        manager.reload_all()
        request.app.state.service = manager.get_default_service()
        svc = manager.get_default_service()
        if svc is None or not any(s.is_ready for s in manager.services.values()):
            detail = svc.load_error if svc else f"No .pt checkpoints found in {manager.settings.checkpoints_dir}"
            raise HTTPException(status_code=404, detail=detail or "No checkpoints loaded.")
        return _health_payload(manager)

    @app.post("/predict", response_model=PredictResponse)
    def predict(
        request: Request,
        payload: dict[str, Any] = Body(...),
        model: str | None = Query(default=None, description="Checkpoint filename in checkpoints/ (e.g. 'crown_best.pt' or 'best.pt')."),
        zoom: int | None = Query(default=None, ge=1, le=22),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
        min_dist_m: float | None = Query(default=None, gt=0.0),
        min_dist_px: int | None = Query(default=None, ge=1),
        gsd: float | None = Query(default=None, gt=0.05, le=5.0),
        buffer_m: float | None = Query(default=None, ge=0.0, le=200.0),
        include_heatmap: bool | None = Query(default=None),
        include_crowns: bool | None = Query(default=None),
        heatmap_max_dim: int | None = Query(default=None, ge=32, le=4096),
    ) -> PredictResponse:
        items_4326, selected_model, opts = _parse_predict_payload(
            payload, model, zoom, threshold, min_dist_m, min_dist_px, gsd, buffer_m, include_heatmap, include_crowns, heatmap_max_dim
        )
        svc = _resolve_model_service(request.app.state.models, selected_model)
        return _run_prediction(svc, items_4326, **opts)

    @app.post("/predict/stream")
    async def predict_stream(
        request: Request,
        payload: dict[str, Any] = Body(...),
        model: str | None = Query(default=None, description="Checkpoint filename in checkpoints/ (e.g. 'crown_best.pt' or 'best.pt')."),
        zoom: int | None = Query(default=None, ge=1, le=22),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
        min_dist_m: float | None = Query(default=None, gt=0.0),
        min_dist_px: int | None = Query(default=None, ge=1),
        gsd: float | None = Query(default=None, gt=0.05, le=5.0),
        buffer_m: float | None = Query(default=None, ge=0.0, le=200.0),
        include_heatmap: bool | None = Query(default=None),
        include_crowns: bool | None = Query(default=None),
        heatmap_max_dim: int | None = Query(default=None, ge=32, le=4096),
    ) -> StreamingResponse:
        items_4326, selected_model, opts = _parse_predict_payload(
            payload, model, zoom, threshold, min_dist_m, min_dist_px, gsd, buffer_m, include_heatmap, include_crowns, heatmap_max_dim
        )
        svc = _resolve_model_service(request.app.state.models, selected_model)
        return _stream_prediction_response(svc, items_4326, **opts)

    @app.post("/predict/upload", response_model=PredictResponse)
    async def predict_upload(
        request: Request,
        file: UploadFile = File(...),
        model: str | None = Query(default=None, description="Checkpoint filename in checkpoints/ (e.g. 'crown_best.pt' or 'best.pt')."),
        layer: str | None = Query(default=None, description="Optional layer name for multi-layer GeoPackage (.gpkg)."),
        zoom: int | None = Query(default=None, ge=1, le=22),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
        min_dist_m: float | None = Query(default=None, gt=0.0),
        min_dist_px: int | None = Query(default=None, ge=1),
        gsd: float | None = Query(default=None, gt=0.05, le=5.0),
        buffer_m: float = Query(default=25.0, ge=0.0, le=200.0),
        include_heatmap: bool = Query(default=True),
        include_crowns: bool = Query(default=True),
        heatmap_max_dim: int = Query(default=1024, ge=32, le=4096),
    ) -> PredictResponse:
        items_4326 = extract_features_from_upload(await file.read(), filename=file.filename, layer=layer)
        svc = _resolve_model_service(request.app.state.models, model)
        return _run_prediction(
            svc, items_4326, zoom=zoom, threshold=threshold, min_dist_m=min_dist_m,
            min_dist_px=min_dist_px, gsd=gsd, buffer_m=buffer_m, include_heatmap=include_heatmap,
            include_crowns=include_crowns, heatmap_max_dim=heatmap_max_dim,
        )

    @app.post("/predict/upload/stream")
    async def predict_upload_stream(
        request: Request,
        file: UploadFile = File(...),
        model: str | None = Query(default=None, description="Checkpoint filename in checkpoints/ (e.g. 'crown_best.pt' or 'best.pt')."),
        layer: str | None = Query(default=None, description="Optional layer name for multi-layer GeoPackage (.gpkg)."),
        zoom: int | None = Query(default=None, ge=1, le=22),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0),
        min_dist_m: float | None = Query(default=None, gt=0.0),
        min_dist_px: int | None = Query(default=None, ge=1),
        gsd: float | None = Query(default=None, gt=0.05, le=5.0),
        buffer_m: float = Query(default=25.0, ge=0.0, le=200.0),
        include_heatmap: bool = Query(default=True),
        include_crowns: bool = Query(default=True),
        heatmap_max_dim: int = Query(default=1024, ge=32, le=4096),
    ) -> StreamingResponse:
        items_4326 = extract_features_from_upload(await file.read(), filename=file.filename, layer=layer)
        svc = _resolve_model_service(request.app.state.models, model)
        return _stream_prediction_response(
            svc, items_4326, zoom=zoom, threshold=threshold, min_dist_m=min_dist_m,
            min_dist_px=min_dist_px, gsd=gsd, buffer_m=buffer_m, include_heatmap=include_heatmap,
            include_crowns=include_crowns, heatmap_max_dim=heatmap_max_dim,
        )

    app.include_router(monitor_router)

    ui_dir = BASE_DIR / "ui"
    if ui_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="ui")

    return app


app = create_app()
