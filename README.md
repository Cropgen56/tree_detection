# Tree Crown Detection & Field Monitor Backend

FastAPI service supporting both the new dual-head **crown circle** ResNet-34 U-Net from `notebooks/tree_crown_detection_colab.ipynb` (auto-detected when a 2-channel checkpoint is loaded) and the legacy 1-channel dot model from `notebooks/tree_detection_colab.ipynb`.

Given field polygons (`.geojson` or `.gpkg`), it fetches Esri World Imagery tiles (reprojected to local UTM at `GSD = 0.30` m/px for the crown model), runs sliding-window inference, and returns:

1. **Per-plot & total tree counts + canopy stats** (`total_tree_count`, `mean_radius_m`, `mean_diameter_m`, `total_crown_area_m2`).
2. **Crown circle polygons** (`crowns` GeoJSON in `EPSG:4326`, buffered in UTM metres).
3. **Tree centres & heatmap overlay**:
   - `trees`: GeoJSON `FeatureCollection` of detected centres (`tree_id`, `poly_id`, `radius_m`, `diameter_m`, `area_m2`, `score`).
   - `plots[].heatmap`: transparent `magma` PNG (`image_base64`) masked to each plot with WGS84 `[west, south, east, north]` bounds (`bounds_4326`).

> **Multiple Models:** Keep your older dot model as `checkpoints/best.pt` and save the new crown model as `checkpoints/crown_best.pt` (any `*.pt` in `checkpoints/` is auto-discovered). Select which model to run in the UI dropdown or via `?model=crown_best.pt` / `?model=best.pt`. `tree_crown_detection_colab.ipynb` trains with `segmentation-models-pytorch==0.5.0`.

## Setup

1. **Place your trained checkpoint** from Google Drive into:
   ```text
   checkpoints/best.pt
   ```
   *(Or set `TREE_MODEL_CKPT=/path/to/best.pt`.)*

2. **Run with your existing `agri` conda environment**:
   ```bash
   conda activate agri
   uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```
   Or directly without activating:
   ```bash
   /Users/ashtikar/miniconda3/envs/agri/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
   ```

   Then open:
   - **Web UI**: `http://localhost:8000/` (served from `ui/`)
   - **Swagger API Docs**: `http://localhost:8000/docs`

   If you start the server before copying `checkpoints/best.pt`, drop the file in and call:
   ```bash
   curl -X POST http://localhost:8000/reload
   ```

## Endpoints

- `GET /health` — Check default model status, active device (`mps` / `cuda` / `cpu`), available checkpoints, and tile cache size.
- `GET /models` — List all discovered `*.pt` checkpoints in `checkpoints/` with `model_type` (`crown` / `dot`), metadata, and default flag.
- `POST /reload` — Rescan `checkpoints/` and reload all `.pt` checkpoints from disk without restarting the server.
- `POST /predict` — Accepts either a raw GeoJSON `FeatureCollection` / `Feature` / `Polygon` / `MultiPolygon`, or:
  ```json
  {
    "geojson": { "type": "FeatureCollection", "features": [...] },
    "threshold": 0.35,
    "min_dist_m": 2.5,
    "include_heatmap": true
  }
  ```
- `POST /predict/upload` — Accepts a multipart `.geojson` or `.gpkg` file upload (`file=@plots.gpkg`, optional `?layer=name`).
- `POST /predict/stream` — Same as `/predict`, streaming live Server-Sent Events (`progress` updates for tile fetching, inference patches, peak detection, heatmap encoding, plus final `result`).
- `POST /predict/upload/stream` — Same as `/predict/upload` (`.geojson` or `.gpkg`), streaming live Server-Sent Events.
- `POST /monitor` & `POST /monitor/stream` — Multi-sensor field monitoring over a date range (defaults to last 6 months) using Microsoft Planetary Computer (`sentinel-2-l2a` NDVI/NDRE/NDMI, `sentinel-1-rtc` RVI/VH dB, `landsat-c2-l2` LST) and CHIRPS rainfall (with Open-Meteo fallback), plus crown-masked indices when detected trees are passed.
- `POST /monitor/upload` & `POST /monitor/upload/stream` — Multipart `.geojson` upload equivalents for field monitoring.

Interactive Swagger docs are available at `http://localhost:8000/docs`.

## Configuration (Environment Variables)

| Variable | Default | Description |
|---|---|---|
| `TREE_MODEL_CKPT` | `checkpoints/best.pt` | Path to trained checkpoint |
| `TREE_DEVICE` | auto (`cuda` → `mps` → `cpu`) | Inference device override |
| `TREE_DEFAULT_ZOOM` | `18` | Fallback zoom if not in checkpoint |
| `TREE_DEFAULT_THRESHOLD` | `0.35` | Fallback peak threshold if not in checkpoint |
| `TREE_DEFAULT_MIN_DIST_M` | `2.5` | Fallback spacing (metres) if `min_dist` not in checkpoint |
| `TREE_BUFFER_M` | `25.0` | Context buffer around each polygon (metres) |
| `TREE_MAX_TILES` | `1500` | Safety cap on Esri tiles per polygon |
| `TREE_TILE_CACHE_SIZE` | `2048` | Max cached Esri tiles in memory |
| `TREE_HEATMAP_MAX_DIM` | `1024` | Max PNG width/height in pixels |

## Running Tests

```bash
/Users/ashtikar/miniconda3/envs/agri/bin/pytest -v
```
