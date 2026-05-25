const API_BASE = "http://127.0.0.1:8000";

const map = L.map("map").setView([31.7917, -7.0926], 6);

L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: "&copy; OpenStreetMap"
}).addTo(map);

let markersLayer = L.layerGroup().addTo(map);
let polyline = null;

function getFormData() {
  const fileInput = document.getElementById("videoInput");
  const conf = document.getElementById("confInput").value;

  if (!fileInput.files.length) {
    alert("Choisir une vidéo d'abord.");
    return null;
  }

  const formData = new FormData();
  formData.append("file", fileInput.files[0]);
  formData.append("conf", conf);
  return formData;
}

async function predictVideo() {
  const formData = getFormData();
  if (!formData) return;

  document.getElementById("status").textContent = "Détection en cours...";
  const res = await fetch(`${API_BASE}/predict-video`, {
    method: "POST",
    body: formData
  });
  const data = await res.json();
  document.getElementById("status").textContent = JSON.stringify(data, null, 2);
}

async function trackVideo() {
  const formData = getFormData();
  if (!formData) return;

  document.getElementById("status").textContent = "Tracking en cours...";
  const res = await fetch(`${API_BASE}/track-video`, {
    method: "POST",
    body: formData
  });
  const data = await res.json();
  document.getElementById("status").textContent = JSON.stringify(data, null, 2);

  await loadMapPoints();
}

async function loadMapPoints() {
  const res = await fetch(`${API_BASE}/latest-map`);
  const data = await res.json();

  markersLayer.clearLayers();
  if (polyline) {
    map.removeLayer(polyline);
  }

  const points = data.points || [];
  const latlngs = points.map(p => [p.lat, p.lon]);

  points.slice(0, 200).forEach(p => {
    L.circleMarker([p.lat, p.lon], {
      radius: 4
    }).bindPopup(`Drone ID: ${p.track_id}<br>Frame: ${p.frame}`).addTo(markersLayer);
  });

  if (latlngs.length > 1) {
    polyline = L.polyline(latlngs, { weight: 3 }).addTo(map);
    map.fitBounds(polyline.getBounds());
  }

  document.getElementById("status").textContent =
    `Carte mise à jour avec ${points.length} points.`;
}
