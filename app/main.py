"""FastAPI application for field-polygon tree counting and heatmap prediction."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import io
import json
from typing import Any

from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
import geopandas as gpd
from pydantic import ValidationError
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import transform as shapely_transform

from app.config import BASE_DIR, Settings, get_settings
from app.inference import PolygonPrediction, TreeDetectorService, _TO_3857, _to_builtin
from app.schemas import (
    HealthResponse,
    HeatmapOverlay,
    PlotPrediction,
    PredictRequest,
    PredictResponse,
)


def _extract_features_from_geojson(payload: dict[str, Any]) -> list[tuple[BaseGeometry, dict[str, Any]]]:
    """Parse GeoJSON FeatureCollection, Feature, or Geometry into (shapely_geom_4326, properties) pairs."""
    gtype = payload.get("type")
    raw_items: list[tuple[dict[str, Any] | None, dict[str, Any]]] = []

    if gtype == "FeatureCollection":
        for feat in payload.get("features") or []:
            if isinstance(feat, dict):
                raw_items.append((feat.get("geometry"), dict(feat.get("properties") or {})))
    elif gtype == "Feature":
        raw_items.append((payload.get("geometry"), dict(payload.get("properties") or {})))
    elif gtype in ("Polygon", "MultiPolygon"):
        raw_items.append((payload, {}))
    else:
        raise HTTPException(
            status_code=422,
            detail="Unsupported GeoJSON type. Expected FeatureCollection, Feature, Polygon, or MultiPolygon.",
        )

    parsed: list[tuple[BaseGeometry, dict[str, Any]]] = []
    for geom_dict, props in raw_items:
        if not geom_dict:
            continue
        try:
            geom = shape(geom_dict)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid GeoJSON geometry: {exc}") from exc
        if geom.is_empty or not geom.is_valid:
            geom = geom.buffer(0) if not geom.is_empty else geom
        if geom.is_empty or geom.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        parsed.append((geom, props))

    if not parsed:
        raise HTTPException(status_code=422, detail="No valid Polygon or MultiPolygon features found.")
    return parsed


def _extract_features_from_upload(raw_bytes: bytes) -> list[tuple[BaseGeometry, dict[str, Any]]]:
    """Read an uploaded GeoJSON file, normalizing any declared CRS to EPSG:4326."""
    try:
        gdf = gpd.read_file(io.BytesIO(raw_bytes))
    except Exception:
        try:
            payload = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Could not parse uploaded GeoJSON: {exc}") from exc
        return _extract_features_from_geojson(payload)

    if gdf.crs is None:
        gdf = gdf.set_crs("EPSG:4326")
    elif str(gdf.crs) != "EPSG:4326":
        gdf = gdf.to_crs("EPSG:4326")

    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    gdf = gdf[gdf.geom_type.isin(["Polygon", "MultiPolygon"])].reset_index(drop=True)
    if len(gdf) == 0:
        raise HTTPException(status_code=422, detail="No valid Polygon or MultiPolygon features found in uploaded file.")

    prop_cols = [c for c in gdf.columns if c != gdf.geometry.name]
    parsed: list[tuple[BaseGeometry, dict[str, Any]]] = []
    for _, row in gdf.iterrows():
        geom = row.geometry
        if not geom.is_valid:
            geom = geom.buffer(0)
        if geom.is_empty:
            continue
        props = {col: (None if row[col] != row[col] else _to_builtin(row[col])) for col in prop_cols}
        parsed.append((geom, props))

    if not parsed:
        raise HTTPException(status_code=422, detail="No valid Polygon or MultiPolygon features found in uploaded file.")
    return parsed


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

        poly_props = {**props, "poly_id": pred.poly_id, "tree_count": pred.tree_count}
        polygon_features.append(
            {
                "type": "Feature",
                "properties": poly_props,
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

    items_4326 = _extract_features_from_geojson(geojson_dict)
    return items_4326, opts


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


def _sse_event(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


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

    async def event_generator():
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, dict[str, Any]] | None] = asyncio.Queue()

        def push(event_name: str, payload: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, (event_name, payload))

        def worker() -> None:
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
                    progress_cb=lambda evt: push("progress", evt),
                )
                resp = _build_response(items_4326, preds, params_used)
                push("result", resp.model_dump())
            except ValueError as exc:
                push("error", {"status_code": 400, "detail": str(exc)})
            except RuntimeError as exc:
                push("error", {"status_code": 502, "detail": str(exc)})
            except Exception as exc:
                push("error", {"status_code": 500, "detail": str(exc)})
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = asyncio.create_task(asyncio.to_thread(worker))
        try:
            while True:
                item = await queue.get()
                if item is None:
                    break
                event_name, data = item
                yield _sse_event(event_name, data)
        finally:
            await task

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI app instance."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.service = TreeDetectorService(resolved_settings)
        yield
        app.state.service.session.close()

    app = FastAPI(
        title="Tree Detection API",
        description="Counts trees inside field polygons and returns probability heatmaps + GeoJSON tree points.",
        version="0.1.0",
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
        payload: dict[str, Any] = Body(
            ...,
            openapi_examples={
                "geojson_polygons": {
                    "summary": "Field polygons (all inference parameters use defaults)",
                    "value": {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "properties": {"plot_name": "Plot 1"},
                                "geometry": {
                                    "type": "Polygon",
                                    "coordinates": [
                                        [
                                            [77.5900, 12.9700],
                                            [77.5908, 12.9700],
                                            [77.5908, 12.9708],
                                            [77.5900, 12.9708],
                                            [77.5900, 12.9700],
                                        ]
                                    ],
                                },
                            }
                        ],
                    },
                }
            },
        ),
        zoom: int | None = Query(default=None, ge=1, le=22, description="Override zoom (default: checkpoint zoom or 18)."),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0, description="Override threshold (default: checkpoint thr or 0.35)."),
        min_dist_m: float | None = Query(default=None, gt=0.0, description="Override min tree spacing in metres (default: checkpoint min_dist or 2.5 m)."),
        min_dist_px: int | None = Query(default=None, ge=1, description="Override min peak distance in pixels."),
        buffer_m: float | None = Query(default=None, ge=0.0, le=200.0, description="Override edge buffer in metres (default: 25.0)."),
        include_heatmap: bool | None = Query(default=None, description="Include base64 PNG heatmap overlay (default: true)."),
        heatmap_max_dim: int | None = Query(default=None, ge=32, le=4096, description="Override max PNG dimension in px (default: 1024)."),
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
        zoom: int | None = Query(default=None, ge=1, le=22, description="Override zoom (default: checkpoint zoom or 18)."),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0, description="Override threshold (default: checkpoint thr or 0.35)."),
        min_dist_m: float | None = Query(default=None, gt=0.0, description="Override min tree spacing in metres (default: checkpoint min_dist or 2.5 m)."),
        min_dist_px: int | None = Query(default=None, ge=1, description="Override min peak distance in pixels."),
        buffer_m: float | None = Query(default=None, ge=0.0, le=200.0, description="Override edge buffer in metres (default: 25.0)."),
        include_heatmap: bool | None = Query(default=None, description="Include base64 PNG heatmap overlay (default: true)."),
        heatmap_max_dim: int | None = Query(default=None, ge=32, le=4096, description="Override max PNG dimension in px (default: 1024)."),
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
        zoom: int | None = Query(default=None, ge=1, le=22, description="Override zoom (default: checkpoint zoom or 18)."),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0, description="Override threshold (default: checkpoint thr or 0.35)."),
        min_dist_m: float | None = Query(default=None, gt=0.0, description="Override min tree spacing in metres (default: checkpoint min_dist or 2.5 m)."),
        min_dist_px: int | None = Query(default=None, ge=1, description="Override min peak distance in pixels."),
        buffer_m: float = Query(default=25.0, ge=0.0, le=200.0, description="Edge buffer around each polygon in metres."),
        include_heatmap: bool = Query(default=True, description="Include base64 PNG heatmap overlay per polygon."),
        heatmap_max_dim: int = Query(default=1024, ge=32, le=4096, description="Max PNG width/height in pixels."),
    ) -> PredictResponse:
        service: TreeDetectorService = request.app.state.service
        raw_bytes = await file.read()
        items_4326 = _extract_features_from_upload(raw_bytes)
        return _run_prediction(
            service,
            items_4326,
            zoom=zoom,
            threshold=threshold,
            min_dist_m=min_dist_m,
            min_dist_px=min_dist_px,
            buffer_m=buffer_m,
            include_heatmap=include_heatmap,
            heatmap_max_dim=heatmap_max_dim,
        )

    @app.post("/predict/upload/stream")
    async def predict_upload_stream(
        request: Request,
        file: UploadFile = File(...),
        zoom: int | None = Query(default=None, ge=1, le=22, description="Override zoom (default: checkpoint zoom or 18)."),
        threshold: float | None = Query(default=None, gt=0.0, lt=1.0, description="Override threshold (default: checkpoint thr or 0.35)."),
        min_dist_m: float | None = Query(default=None, gt=0.0, description="Override min tree spacing in metres (default: checkpoint min_dist or 2.5 m)."),
        min_dist_px: int | None = Query(default=None, ge=1, description="Override min peak distance in pixels."),
        buffer_m: float = Query(default=25.0, ge=0.0, le=200.0, description="Edge buffer around each polygon in metres."),
        include_heatmap: bool = Query(default=True, description="Include base64 PNG heatmap overlay per polygon."),
        heatmap_max_dim: int = Query(default=1024, ge=32, le=4096, description="Max PNG width/height in pixels."),
    ) -> StreamingResponse:
        service: TreeDetectorService = request.app.state.service
        raw_bytes = await file.read()
        items_4326 = _extract_features_from_upload(raw_bytes)
        return _stream_prediction_response(
            service,
            items_4326,
            zoom=zoom,
            threshold=threshold,
            min_dist_m=min_dist_m,
            min_dist_px=min_dist_px,
            buffer_m=buffer_m,
            include_heatmap=include_heatmap,
            heatmap_max_dim=heatmap_max_dim,
        )

    ui_dir = BASE_DIR / "ui"
    if ui_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(ui_dir), html=True), name="ui")

    return app


app = create_app()
