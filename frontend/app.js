const API_URL = "http://127.0.0.1:8000";

const map = L.map("map").setView([31.7917, -7.0926], 6);

L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: "© OpenStreetMap"
}).addTo(map);

let activeMarker = null;

async function loadRegions() {
  const response = await fetch(`${API_URL}/regions`);
  const regions = await response.json();

  Object.keys(regions).forEach(regionName => {
    const region = regions[regionName];

    const marker = L.marker([region.lat, region.lng]).addTo(map);

    marker.bindPopup(`
      <b>${regionName}</b><br>
      Source: ${region.source_type}<br>
      Status: monitored
    `);

    marker.on("click", () => {
      startRegionStream(regionName, region.lat, region.lng);
    });
  });
}

function startRegionStream(regionName, lat, lng) {
  const mode = document.getElementById("modeSelect").value;
  const conf = document.getElementById("confInput").value;

  document.getElementById("selectedRegion").innerText = regionName;
  document.getElementById("selectedMode").innerText = mode;
  document.getElementById("selectedConf").innerText = conf;

  document.getElementById("status").innerText =
    `Live ${mode} started for ${regionName}`;

  const streamUrl = `${API_URL}/stream/${regionName}?mode=${mode}&conf=${conf}&t=${Date.now()}`;

  document.getElementById("streamBox").innerHTML = `
    <img src="${streamUrl}" alt="Live detection stream">
  `;

  if (activeMarker) {
    map.removeLayer(activeMarker);
  }

  activeMarker = L.circleMarker([lat, lng], {
    radius: 12,
    color: "red",
    fillColor: "#ef4444",
    fillOpacity: 0.8
  }).addTo(map);

  activeMarker.bindPopup(`
    <b>Active monitoring</b><br>
    Region: ${regionName}<br>
    Mode: ${mode}
  `).openPopup();

  map.setView([lat, lng], 9);
}

loadRegions();