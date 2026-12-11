// Use same-origin when served by FastAPI, or localhost:8000 when opened via file://
const API_BASE =
  window.location.protocol === "file:" ? "http://localhost:8000" : "";

const healthBadge = document.getElementById("healthBadge");
const jumpForm = document.getElementById("jumpForm");
const jumpInput = document.getElementById("jumpInput");
const geojsonFileInput = document.getElementById("geojsonFile");
const fileLabel = document.getElementById("fileLabel");
const inputSummary = document.getElementById("inputSummary");
const clearBtn = document.getElementById("clearBtn");
const predictBtn = document.getElementById("predictBtn");
const statusMsg = document.getElementById("statusMsg");
const progressPanel = document.getElementById("progressPanel");
const progressStage = document.getElementById("progressStage");
const progressPct = document.getElementById("progressPct");
const progressFill = document.getElementById("progressFill");
const progressLog = document.getElementById("progressLog");

const paramThreshold = document.getElementById("paramThreshold");
const paramMinDist = document.getElementById("paramMinDist");
const paramBuffer = document.getElementById("paramBuffer");
const paramZoom = document.getElementById("paramZoom");
const paramIncludeHeatmap = document.getElementById("paramIncludeHeatmap");

const resultsSection = document.getElementById("resultsSection");
const totalTreesVal = document.getElementById("totalTreesVal");
const totalPlotsVal = document.getElementById("totalPlotsVal");
const plotsList = document.getElementById("plotsList");
const jsonOutput = document.getElementById("jsonOutput");
const copyJsonBtn = document.getElementById("copyJsonBtn");
const downloadTreesBtn = document.getElementById("downloadTreesBtn");
const downloadPolysBtn = document.getElementById("downloadPolysBtn");

const toggleHeatmap = document.getElementById("toggleHeatmap");
const toggleTrees = document.getElementById("toggleTrees");
const opacitySlider = document.getElementById("opacitySlider");

// Map initialization with Esri World Imagery + optional OSM reference layer
const map = L.map("map", { center: [12.9704, 77.5904], zoom: 17, maxZoom: 21 });

// Custom Esri GridLayer: caps native fetch at zoom 18 (upscales cleanly past 18) and
// uses ?blankTile=false + parent-tile fallback so "Map data not yet available" never appears.
const EsriFallbackLayer = L.GridLayer.extend({
  createTile(coords, done) {
    // Keep outer tile element untouched for Leaflet's absolute positioning; clip inside inner wrapper
    const tile = document.createElement("div");
    const clip = document.createElement("div");
    clip.style.position = "relative";
    clip.style.width = "100%";
    clip.style.height = "100%";
    clip.style.overflow = "hidden";
    tile.appendChild(clip);

    const maxIndex = Math.pow(2, coords.z);
    if (coords.y < 0 || coords.y >= maxIndex || coords.x < 0 || coords.x >= maxIndex) {
      queueMicrotask(() => done(null, tile));
      return tile;
    }

    const img = document.createElement("img");
    img.alt = "";
    img.style.position = "absolute";
    img.style.maxWidth = "none";
    img.style.maxHeight = "none";
    clip.appendChild(img);

    let dz = 0;
    const maxFallbackSteps = 4;

    const tryLoad = () => {
      const pz = coords.z - dz;
      const scale = Math.pow(2, dz);
      const px = Math.floor(coords.x / scale);
      const py = Math.floor(coords.y / scale);
      const ox = coords.x - px * scale;
      const oy = coords.y - py * scale;

      img.style.width = `${256 * scale}px`;
      img.style.height = `${256 * scale}px`;
      img.style.left = `${-ox * 256}px`;
      img.style.top = `${-oy * 256}px`;
      img.src = `https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/${pz}/${py}/${px}?blankTile=false`;
    };

    img.onload = () => done(null, tile);
    img.onerror = () => {
      if (dz < maxFallbackSteps && coords.z - dz > 10) {
        dz += 1;
        tryLoad();
      } else {
        done(new Error("Tile unavailable"), tile);
      }
    };

    tryLoad();
    return tile;
  },
});

const esriLayer = new EsriFallbackLayer({
  maxZoom: 21,
  maxNativeZoom: 18,
  bounds: [[-85.05112878, -180], [85.05112878, 180]],
  attribution: "Esri World Imagery",
}).addTo(map);

const osmLayer = L.tileLayer(
  "https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png",
  { maxZoom: 21, maxNativeZoom: 19, attribution: "OpenStreetMap" }
);

const drawnItems = new L.FeatureGroup().addTo(map);
const heatmapLayerGroup = L.layerGroup().addTo(map);
const treesLayerGroup = L.layerGroup().addTo(map);

L.control.layers(
  { "Esri Satellite": esriLayer, "OpenStreetMap": osmLayer },
  { "Field Polygons": drawnItems, "Heatmap": heatmapLayerGroup, "Predicted Trees": treesLayerGroup },
  { position: "topright" }
).addTo(map);

const drawControl = new L.Control.Draw({
  edit: { featureGroup: drawnItems },
  draw: {
    polygon: { allowIntersection: false, showArea: true },
    rectangle: true,
    polyline: false,
    circle: false,
    circlemarker: false,
    marker: false,
  },
});
map.addControl(drawControl);

let uploadedFile = null;
let lastResponse = null;
let heatmapOverlays = [];

function setStatus(text, kind = "") {
  statusMsg.textContent = text;
  statusMsg.className = "status-msg" + (kind ? ` ${kind}` : "");
}

function updateInputState() {
  const drawnCount = drawnItems.getLayers().length;
  if (uploadedFile) {
    inputSummary.textContent = `Ready to upload: ${uploadedFile.name}`;
    predictBtn.disabled = false;
  } else if (drawnCount > 0) {
    inputSummary.textContent = `${drawnCount} drawn polygon${drawnCount === 1 ? "" : "s"} ready.`;
    predictBtn.disabled = false;
  } else {
    inputSummary.textContent = "No polygons selected yet.";
    predictBtn.disabled = true;
  }
}

async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/health`);
    const data = await res.json();
    if (data.model_loaded) {
      healthBadge.textContent = `Ready (${data.device})`;
      healthBadge.className = "badge badge-ok";
      const thr = data.model_meta?.thr;
      const zoom = data.model_meta?.zoom;
      if (thr !== undefined) paramThreshold.placeholder = Number(thr).toFixed(2);
      if (zoom !== undefined) paramZoom.placeholder = String(zoom);
    } else {
      healthBadge.textContent = "No checkpoint";
      healthBadge.className = "badge badge-warn";
      setStatus(`Put best.pt at ${data.ckpt_path} and restart or reload.`, "error");
    }
  } catch (err) {
    healthBadge.textContent = "Offline";
    healthBadge.className = "badge badge-err";
    setStatus("Cannot reach FastAPI server. Start uvicorn on port 8000.", "error");
  }
}

map.on(L.Draw.Event.CREATED, (e) => {
  uploadedFile = null;
  fileLabel.textContent = "Choose GeoJSON file...";
  geojsonFileInput.value = "";
  drawnItems.addLayer(e.layer);
  updateInputState();
});

map.on(L.Draw.Event.EDITED, updateInputState);
map.on(L.Draw.Event.DELETED, updateInputState);

geojsonFileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (!file) return;
  uploadedFile = file;
  fileLabel.textContent = file.name;
  drawnItems.clearLayers();
  setStatus("");

  // Preview GeoJSON on map if it is standard WGS84
  try {
    const parsed = JSON.parse(await file.text());
    const preview = L.geoJSON(parsed, {
      style: { color: "#38bdf8", weight: 2, fillOpacity: 0.08 },
    });
    preview.eachLayer((layer) => drawnItems.addLayer(layer));
    const bounds = drawnItems.getBounds();
    if (bounds.isValid()) {
      map.fitBounds(bounds, { padding: [30, 30], maxZoom: 19 });
    }
  } catch {
    // Non-4326 or special file will still be handled server-side by /predict/upload
  }
  updateInputState();
});

clearBtn.addEventListener("click", () => {
  uploadedFile = null;
  geojsonFileInput.value = "";
  fileLabel.textContent = "Choose GeoJSON file...";
  drawnItems.clearLayers();
  heatmapLayerGroup.clearLayers();
  treesLayerGroup.clearLayers();
  heatmapOverlays = [];
  lastResponse = null;
  resultsSection.classList.add("hidden");
  progressPanel.classList.add("hidden");
  progressLog.innerHTML = "";
  setStatus("");
  updateInputState();
});

jumpForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const q = jumpInput.value.trim();
  if (!q) return;

  const coordMatch = q.match(/^(-?\d+(?:\.\d+)?)\s*[,\s]\s*(-?\d+(?:\.\d+)?)$/);
  if (coordMatch) {
    const lat = parseFloat(coordMatch[1]);
    const lon = parseFloat(coordMatch[2]);
    map.setView([lat, lon], 18);
    return;
  }

  try {
    setStatus("Searching location...");
    const resp = await fetch(
      `https://nominatim.openstreetmap.org/search?format=json&limit=1&q=${encodeURIComponent(q)}`
    );
    const items = await resp.json();
    if (items.length > 0) {
      map.setView([parseFloat(items[0].lat), parseFloat(items[0].lon)], 17);
      setStatus("");
    } else {
      setStatus("Location not found.", "error");
    }
  } catch {
    setStatus("Location lookup failed; try entering lat, lon directly.", "error");
  }
});

function buildQueryString() {
  const params = new URLSearchParams();
  if (paramThreshold.value !== "") params.set("threshold", paramThreshold.value);
  if (paramMinDist.value !== "") params.set("min_dist_m", paramMinDist.value);
  if (paramBuffer.value !== "") params.set("buffer_m", paramBuffer.value);
  if (paramZoom.value !== "") params.set("zoom", paramZoom.value);
  params.set("include_heatmap", paramIncludeHeatmap.checked ? "true" : "false");
  const qs = params.toString();
  return qs ? `?${qs}` : "";
}

function renderResults(data) {
  lastResponse = data;
  heatmapLayerGroup.clearLayers();
  treesLayerGroup.clearLayers();
  heatmapOverlays = [];
  plotsList.innerHTML = "";

  totalTreesVal.textContent = String(data.total_tree_count);
  totalPlotsVal.textContent = String(data.plots.length);

  // If uploaded file had non-4326 CRS, ensure returned polygons are shown on map
  if (drawnItems.getLayers().length === 0 && data.polygons?.features?.length) {
    L.geoJSON(data.polygons, {
      style: { color: "#38bdf8", weight: 2, fillOpacity: 0.08 },
    }).eachLayer((layer) => drawnItems.addLayer(layer));
  }

  const opacity = parseFloat(opacitySlider.value);

  data.plots.forEach((plot, idx) => {
    let overlayBounds = null;
    if (plot.heatmap?.image_base64 && plot.heatmap?.bounds_4326) {
      const [west, south, east, north] = plot.heatmap.bounds_4326;
      overlayBounds = [[south, west], [north, east]];
      const overlay = L.imageOverlay(
        `data:${plot.heatmap.content_type};base64,${plot.heatmap.image_base64}`,
        overlayBounds,
        { opacity, interactive: false }
      );
      overlay.addTo(heatmapLayerGroup);
      heatmapOverlays.push(overlay);
    }

    const label =
      plot.properties?.plot_name ||
      plot.properties?.name ||
      plot.properties?.id ||
      `Plot #${plot.poly_id}`;

    const item = document.createElement("div");
    item.className = "plot-item";
    item.innerHTML = `<span>${escapeHtml(String(label))}</span><span class="plot-count">${plot.tree_count} trees</span>`;
    item.addEventListener("click", () => {
      if (overlayBounds) {
        map.fitBounds(overlayBounds, { padding: [30, 30], maxZoom: 19 });
      } else {
        const feat = data.polygons?.features?.[idx];
        if (feat) map.fitBounds(L.geoJSON(feat).getBounds(), { padding: [30, 30], maxZoom: 19 });
      }
    });
    plotsList.appendChild(item);
  });

  if (data.trees?.features?.length) {
    L.geoJSON(data.trees, {
      pointToLayer: (feature, latlng) =>
        L.circleMarker(latlng, {
          radius: 4,
          color: "#000000",
          weight: 1,
          fillColor: "#fde047",
          fillOpacity: 0.95,
        }),
      onEachFeature: (feature, layer) => {
        const p = feature.properties || {};
        layer.bindPopup(`Plot #${p.poly_id}<br/>Confidence: ${Number(p.score).toFixed(3)}`);
      },
    }).addTo(treesLayerGroup);
  }

  syncLayerVisibility();

  const bounds = drawnItems.getBounds();
  if (bounds.isValid()) {
    map.fitBounds(bounds, { padding: [30, 30], maxZoom: 19 });
  }

  // Abbreviate huge base64 strings in the on-screen preview so the browser stays snappy
  const previewCopy = JSON.parse(JSON.stringify(data));
  previewCopy.plots.forEach((p) => {
    if (p.heatmap?.image_base64) {
      p.heatmap.image_base64 = `<base64 PNG, ${p.heatmap.image_base64.length} chars>`;
    }
  });
  jsonOutput.textContent = JSON.stringify(previewCopy, null, 2);
  resultsSection.classList.remove("hidden");
}

function syncLayerVisibility() {
  if (toggleHeatmap.checked) {
    if (!map.hasLayer(heatmapLayerGroup)) map.addLayer(heatmapLayerGroup);
  } else {
    if (map.hasLayer(heatmapLayerGroup)) map.removeLayer(heatmapLayerGroup);
  }

  if (toggleTrees.checked) {
    if (!map.hasLayer(treesLayerGroup)) map.addLayer(treesLayerGroup);
  } else {
    if (map.hasLayer(treesLayerGroup)) map.removeLayer(treesLayerGroup);
  }
}

toggleHeatmap.addEventListener("change", syncLayerVisibility);
toggleTrees.addEventListener("change", syncLayerVisibility);
opacitySlider.addEventListener("input", () => {
  const val = parseFloat(opacitySlider.value);
  heatmapOverlays.forEach((ov) => ov.setOpacity(val));
});

function computeProgressPct(evt) {
  const total = Math.max(1, evt.plot_total || 1);
  const idx = Math.max(0, (evt.plot_index || 1) - 1);
  if (evt.stage === "starting") return 2;

  let frac = 0.05;
  if (evt.stage === "fetching_imagery") {
    const ratio = evt.tiles_total ? (evt.tiles_done || 0) / evt.tiles_total : 0;
    frac = 0.05 + 0.30 * ratio;
  } else if (evt.stage === "running_inference") {
    const ratio = evt.patches_total ? (evt.patches_done || 0) / evt.patches_total : 0;
    frac = 0.35 + 0.50 * ratio;
  } else if (evt.stage === "detecting_trees") {
    frac = 0.90;
  } else if (evt.stage === "rendering_heatmap") {
    frac = 0.96;
  } else if (evt.stage === "plot_done") {
    frac = 1.0;
  }

  return Math.min(99, Math.max(2, Math.round(((idx + frac) / total) * 100)));
}

let lastProgressStepKey = null;

function resetProgressUI() {
  lastProgressStepKey = null;
  progressLog.innerHTML = "";
  progressFill.style.width = "2%";
  progressPct.textContent = "2%";
  progressStage.textContent = "Starting...";
  progressPanel.classList.remove("hidden");
}

function handleProgressEvent(evt) {
  const pct = computeProgressPct(evt);
  progressFill.style.width = `${pct}%`;
  progressPct.textContent = `${pct}%`;
  progressStage.textContent = evt.message || evt.stage;

  const stepKey = `${evt.plot_index || 0}:${evt.stage}`;
  const lastLi = progressLog.lastElementChild;

  if (lastLi && lastProgressStepKey === stepKey) {
    lastLi.textContent = `● ${evt.message}`;
  } else {
    if (lastLi && lastLi.classList.contains("active")) {
      lastLi.classList.remove("active");
      lastLi.classList.add("done");
      lastLi.textContent = lastLi.textContent.replace(/^●\s*/, "✓ ");
    }
    const li = document.createElement("li");
    li.className = evt.stage === "plot_done" ? "done" : "active";
    li.textContent = `${evt.stage === "plot_done" ? "✓" : "●"} ${evt.message}`;
    progressLog.appendChild(li);
    lastProgressStepKey = stepKey;
  }

  progressLog.scrollTop = progressLog.scrollHeight;
}

function finalizeProgressUI(ok, finalMessage) {
  const lastLi = progressLog.lastElementChild;
  if (lastLi && lastLi.classList.contains("active")) {
    lastLi.classList.remove("active");
    lastLi.classList.add(ok ? "done" : "error");
    lastLi.textContent = lastLi.textContent.replace(/^●\s*/, ok ? "✓ " : "✕ ");
  }
  if (ok) {
    progressFill.style.width = "100%";
    progressPct.textContent = "100%";
  }
  progressStage.textContent = finalMessage;
}

async function consumeSseStream(resp) {
  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finalResult = null;

  const dispatchBlock = (block) => {
    if (!block.trim()) return;
    let eventName = "message";
    const dataLines = [];
    for (const line of block.split(/\r?\n/)) {
      if (line.startsWith("event:")) {
        eventName = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }
    if (!dataLines.length) return;
    const payload = JSON.parse(dataLines.join("\n"));
    if (eventName === "progress") {
      handleProgressEvent(payload);
    } else if (eventName === "result") {
      finalResult = payload;
    } else if (eventName === "error") {
      throw new Error(payload.detail || "Streaming inference error");
    }
  };

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split(/\r?\n\r?\n/);
    buffer = parts.pop() || "";
    for (const part of parts) {
      dispatchBlock(part);
    }
  }
  if (buffer.trim()) {
    dispatchBlock(buffer);
  }
  if (!finalResult) {
    throw new Error("Stream ended without a final result.");
  }
  return finalResult;
}

predictBtn.addEventListener("click", async () => {
  predictBtn.disabled = true;
  resetProgressUI();
  setStatus("Streaming live progress...");

  try {
    const qs = buildQueryString();
    let resp;

    if (uploadedFile) {
      const formData = new FormData();
      formData.append("file", uploadedFile);
      resp = await fetch(`${API_BASE}/predict/upload/stream${qs}`, {
        method: "POST",
        body: formData,
      });
    } else {
      const geojson = drawnItems.toGeoJSON();
      resp = await fetch(`${API_BASE}/predict/stream${qs}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(geojson),
      });
    }

    if (!resp.ok) {
      let detail = `HTTP ${resp.status}`;
      try {
        const errBody = await resp.json();
        detail = errBody.detail || detail;
      } catch {}
      throw new Error(detail);
    }

    const body = await consumeSseStream(resp);
    finalizeProgressUI(true, `Done — ${body.total_tree_count} trees detected`);
    renderResults(body);
    setStatus(`Done — detected ${body.total_tree_count} trees.`, "ok");
  } catch (err) {
    finalizeProgressUI(false, `Failed: ${err.message}`);
    setStatus(`Error: ${err.message}`, "error");
  } finally {
    updateInputState();
  }
});

copyJsonBtn.addEventListener("click", async () => {
  if (!lastResponse) return;
  await navigator.clipboard.writeText(JSON.stringify(lastResponse, null, 2));
  setStatus("Copied full JSON response to clipboard.", "ok");
});

function downloadJson(filename, obj) {
  const blob = new Blob([JSON.stringify(obj, null, 2)], { type: "application/geo+json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

downloadTreesBtn.addEventListener("click", () => {
  if (lastResponse?.trees) downloadJson("predicted_trees.geojson", lastResponse.trees);
});

downloadPolysBtn.addEventListener("click", () => {
  if (lastResponse?.polygons) downloadJson("polygons_with_counts.geojson", lastResponse.polygons);
});

function escapeHtml(str) {
  return str.replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  }[ch]));
}

checkHealth();
updateInputState();
