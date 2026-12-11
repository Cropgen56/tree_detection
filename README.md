# Tree Detection FastAPI Backend

FastAPI service built from `notebooks/tree_detection_colab.ipynb` (ResNet-34 U-Net). Given GeoJSON field polygons, it fetches Esri World Imagery tiles, runs sliding-window heatmap inference, and returns:

1. **Per-plot & total tree counts** (`total_tree_count`, `plots[].tree_count`, and `polygons` GeoJSON with `tree_count`).
2. **Prediction heatmap & tree points**:
   - `plots[].heatmap`: transparent `magma` PNG (`image_base64`) cropped/masked to each plot with exact WGS84 `[west, south, east, north]` bounds (`bounds_4326`) for Leaflet/Mapbox `ImageOverlay`.
   - `trees`: GeoJSON `FeatureCollection` of detected tree `Point` features (`poly_id`, `score`) in `EPSG:4326`.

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

- `GET /health` — Check whether `best.pt` is loaded, active device (`mps` / `cuda` / `cpu`), checkpoint metadata (`thr`, `zoom`, `min_dist`, `crop`), and tile cache size.
- `POST /reload` — Reload `checkpoints/best.pt` from disk without restarting the server.
- `POST /predict` — Accepts either a raw GeoJSON `FeatureCollection` / `Feature` / `Polygon` / `MultiPolygon`, or:
  ```json
  {
    "geojson": { "type": "FeatureCollection", "features": [...] },
    "threshold": 0.35,
    "min_dist_m": 2.5,
    "include_heatmap": true
  }
  ```
- `POST /predict/upload` — Accepts a multipart `.geojson` file upload (`file=@plots.geojson`).
- `POST /predict/stream` — Same as `/predict`, streaming live Server-Sent Events (`progress` updates for tile fetching, inference patches, peak detection, heatmap encoding, plus final `result`).
- `POST /predict/upload/stream` — Same as `/predict/upload`, streaming live Server-Sent Events.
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
