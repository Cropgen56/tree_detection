window.TreeApp = window.TreeApp || {};

window.TreeApp.initCounter = function initCounter(ctx) {
  const { apiBase, mapCtrl, state, consumeSseStream, createProgressController, escapeHtml } = ctx;

  const predictBtn = document.getElementById("predictBtn");
  const statusEl = document.getElementById("counterStatus");
  const resultsEl = document.getElementById("counterResults");
  const totalTreesVal = document.getElementById("totalTreesVal");
  const totalPlotsVal = document.getElementById("totalPlotsVal");
  const plotsList = document.getElementById("counterPlotsList");
  const jsonOutput = document.getElementById("jsonOutput");
  const copyJsonBtn = document.getElementById("copyJsonBtn");
  const downloadTreesBtn = document.getElementById("downloadTreesBtn");
  const downloadPolysBtn = document.getElementById("downloadPolysBtn");

  const paramThreshold = document.getElementById("paramThreshold");
  const paramMinDist = document.getElementById("paramMinDist");
  const paramBuffer = document.getElementById("paramBuffer");
  const paramZoom = document.getElementById("paramZoom");
  const paramIncludeHeatmap = document.getElementById("paramIncludeHeatmap");

  const toggleHeatmap = document.getElementById("toggleHeatmap");
  const toggleTrees = document.getElementById("toggleTrees");
  const opacitySlider = document.getElementById("counterOpacity");

  let heatmapOverlays = [];

  const progress = createProgressController(
    document.getElementById("counterProgress"),
    (evt) => {
      const total = Math.max(1, evt.plot_total || 1);
      const idx = Math.max(0, (evt.plot_index || 1) - 1);
      if (evt.stage === "starting") return 2;
      let frac = 0.05;
      if (evt.stage === "fetching_imagery") {
        frac = 0.05 + 0.30 * (evt.tiles_total ? (evt.tiles_done || 0) / evt.tiles_total : 0);
      } else if (evt.stage === "running_inference") {
        frac = 0.35 + 0.50 * (evt.patches_total ? (evt.patches_done || 0) / evt.patches_total : 0);
      } else if (evt.stage === "detecting_trees") {
        frac = 0.90;
      } else if (evt.stage === "rendering_heatmap") {
        frac = 0.96;
      } else if (evt.stage === "plot_done") {
        frac = 1.0;
      }
      return Math.min(99, Math.max(2, Math.round(((idx + frac) / total) * 100)));
    }
  );

  function setStatus(text, kind = "") {
    statusEl.textContent = text;
    statusEl.className = "status-msg" + (kind ? ` ${kind}` : "");
  }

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

  function syncLayers() {
    const { map, heatmapGroup, treesGroup } = mapCtrl;
    if (toggleHeatmap.checked) {
      if (!map.hasLayer(heatmapGroup)) map.addLayer(heatmapGroup);
    } else if (map.hasLayer(heatmapGroup)) {
      map.removeLayer(heatmapGroup);
    }
    if (toggleTrees.checked) {
      if (!map.hasLayer(treesGroup)) map.addLayer(treesGroup);
    } else if (map.hasLayer(treesGroup)) {
      map.removeLayer(treesGroup);
    }
  }

  function renderResults(data) {
    state.lastPredictResponse = data;
    mapCtrl.heatmapGroup.clearLayers();
    heatmapOverlays = [];
    plotsList.innerHTML = "";

    totalTreesVal.textContent = String(data.total_tree_count);
    totalPlotsVal.textContent = String(data.plots.length);

    if (mapCtrl.drawnItems.getLayers().length === 0 && data.polygons?.features?.length) {
      L.geoJSON(data.polygons, {
        style: { color: "#38bdf8", weight: 2, fillOpacity: 0.08 },
      }).eachLayer((layer) => mapCtrl.drawnItems.addLayer(layer));
    }

    const opacity = parseFloat(opacitySlider.value);
    data.plots.forEach((plot, idx) => {
      let overlayBounds = null;
      if (plot.heatmap?.image_base64 && plot.heatmap?.bounds_4326) {
        const [west, south, east, north] = plot.heatmap.bounds_4326;
        overlayBounds = [[south, west], [north, east]];
        const ov = L.imageOverlay(
          `data:${plot.heatmap.content_type};base64,${plot.heatmap.image_base64}`,
          overlayBounds,
          { opacity, interactive: false }
        );
        ov.addTo(mapCtrl.heatmapGroup);
        heatmapOverlays.push(ov);
      }

      const label =
        plot.properties?.plot_name ||
        plot.properties?.name ||
        plot.properties?.id ||
        `Plot #${plot.poly_id}`;

      const item = document.createElement("div");
      item.className = "plot-item";
      item.innerHTML = `<span>${escapeHtml(label)}</span><span class="plot-count">${plot.tree_count} trees</span>`;
      item.addEventListener("click", () => {
        if (overlayBounds) {
          mapCtrl.map.fitBounds(overlayBounds, { padding: [30, 30], maxZoom: 19 });
        } else if (data.polygons?.features?.[idx]) {
          mapCtrl.map.fitBounds(L.geoJSON(data.polygons.features[idx]).getBounds(), { padding: [30, 30], maxZoom: 19 });
        }
      });
      plotsList.appendChild(item);
    });

    mapCtrl.renderTreeDots(data.trees);
    syncLayers();
    mapCtrl.fitPolygons();

    const preview = JSON.parse(JSON.stringify(data));
    preview.plots.forEach((p) => {
      if (p.heatmap?.image_base64) {
        p.heatmap.image_base64 = `<base64 PNG, ${p.heatmap.image_base64.length} chars>`;
      }
    });
    jsonOutput.textContent = JSON.stringify(preview, null, 2);
    resultsEl.classList.remove("hidden");
  }

  toggleHeatmap.addEventListener("change", syncLayers);
  toggleTrees.addEventListener("change", syncLayers);
  opacitySlider.addEventListener("input", () => {
    const val = parseFloat(opacitySlider.value);
    heatmapOverlays.forEach((ov) => ov.setOpacity(val));
  });

  predictBtn.addEventListener("click", async () => {
    predictBtn.disabled = true;
    progress.reset();
    setStatus("Streaming live progress...");

    try {
      const qs = buildQueryString();
      let resp;
      if (state.uploadedFile) {
        const formData = new FormData();
        formData.append("file", state.uploadedFile);
        resp = await fetch(`${apiBase}/predict/upload/stream${qs}`, { method: "POST", body: formData });
      } else {
        resp = await fetch(`${apiBase}/predict/stream${qs}`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(mapCtrl.drawnItems.toGeoJSON()),
        });
      }
      const body = await consumeSseStream(resp, (evt) => progress.update(evt));
      progress.finish(true, `Done — ${body.total_tree_count} trees detected`);
      renderResults(body);
      setStatus(`Done — detected ${body.total_tree_count} trees.`, "ok");
    } catch (err) {
      progress.finish(false, `Failed: ${err.message}`);
      setStatus(`Error: ${err.message}`, "error");
    } finally {
      ctx.syncInputState();
    }
  });

  copyJsonBtn.addEventListener("click", async () => {
    if (!state.lastPredictResponse) return;
    await navigator.clipboard.writeText(JSON.stringify(state.lastPredictResponse, null, 2));
    setStatus("Copied full JSON response.", "ok");
  });

  function downloadJson(name, obj) {
    const blob = new Blob([JSON.stringify(obj, null, 2)], { type: "application/geo+json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = name;
    a.click();
    URL.revokeObjectURL(url);
  }

  downloadTreesBtn.addEventListener("click", () => {
    if (state.lastPredictResponse?.trees) downloadJson("predicted_trees.geojson", state.lastPredictResponse.trees);
  });
  downloadPolysBtn.addEventListener("click", () => {
    if (state.lastPredictResponse?.polygons) downloadJson("polygons_with_counts.geojson", state.lastPredictResponse.polygons);
  });

  return {
    setHealthPlaceholders(meta) {
      if (meta?.thr !== undefined) paramThreshold.placeholder = Number(meta.thr).toFixed(2);
      if (meta?.zoom !== undefined) paramZoom.placeholder = String(meta.zoom);
    },
    setEnabled(hasInput) {
      predictBtn.disabled = !hasInput;
    },
    setStatus,
    reset() {
      heatmapOverlays = [];
      resultsEl.classList.add("hidden");
      progress.hide();
      setStatus("");
    },
  };
};
