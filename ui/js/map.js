window.TreeApp = window.TreeApp || {};

window.TreeApp.initMap = function initMap() {
  const map = L.map("map", { center: [12.9704, 77.5904], zoom: 17, maxZoom: 21 });

  // Custom Esri GridLayer: caps native fetch at zoom 18 and falls back to parent tiles on 404.
  const EsriFallbackLayer = L.GridLayer.extend({
    createTile(coords, done) {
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
        if (dz < 4 && coords.z - dz > 10) {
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
  const heatmapGroup = new L.LayerGroup().addTo(map);
  const crownsGroup = new L.LayerGroup().addTo(map);
  const treesGroup = new L.LayerGroup().addTo(map);
  const indexGroup = new L.LayerGroup().addTo(map);

  L.control.layers(
    { "Esri Satellite": esriLayer, "OpenStreetMap": osmLayer },
    {
      "Field Polygons": drawnItems,
      "Crown Circles": crownsGroup,
      "Tree Heatmap": heatmapGroup,
      "Tree Dots": treesGroup,
      "Satellite Index": indexGroup,
    },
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

  function formatTreePopup(p) {
    const lines = [];
    if (p.tree_id !== undefined) lines.push(`Tree #${p.tree_id} (Plot #${p.poly_id})`);
    else lines.push(`Plot #${p.poly_id}`);
    if (p.radius_m !== undefined && p.radius_m !== null) {
      lines.push(`Radius: ${Number(p.radius_m).toFixed(2)} m (Ø ${Number(p.diameter_m).toFixed(2)} m)`);
      lines.push(`Area: ${Number(p.area_m2).toFixed(2)} m²`);
    }
    lines.push(`Score: ${Number(p.score).toFixed(3)}`);
    return lines.join("<br/>");
  }

  return {
    map,
    drawnItems,
    heatmapGroup,
    crownsGroup,
    treesGroup,
    indexGroup,
    fitPolygons() {
      const b = drawnItems.getBounds();
      if (b.isValid()) map.fitBounds(b, { padding: [30, 30], maxZoom: 19 });
    },
    renderCrowns(crownsGeoJson) {
      crownsGroup.clearLayers();
      if (!crownsGeoJson?.features?.length) return;
      L.geoJSON(crownsGeoJson, {
        style: {
          color: "#42ff61",
          weight: 1.5,
          fillColor: "#22c55e",
          fillOpacity: 0.14,
        },
        onEachFeature: (feature, layer) => {
          layer.bindPopup(formatTreePopup(feature.properties || {}));
        },
      }).addTo(crownsGroup);
    },
    renderTreeDots(treesGeoJson) {
      treesGroup.clearLayers();
      if (!treesGeoJson?.features?.length) return;
      L.geoJSON(treesGeoJson, {
        pointToLayer: (feature, latlng) =>
          L.circleMarker(latlng, {
            radius: 3.5,
            color: "#000000",
            weight: 1,
            fillColor: "#fde047",
            fillOpacity: 0.95,
          }),
        onEachFeature: (feature, layer) => {
          layer.bindPopup(formatTreePopup(feature.properties || {}));
        },
      }).addTo(treesGroup);
    },
  };
};
