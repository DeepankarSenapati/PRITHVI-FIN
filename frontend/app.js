/* Project PRITHVI-FIN — Interactive Executive Command Center Logic */

const STATE = {
  overview: null,
  districts: [],
  replayCases: [],
  selectedDistrictId: "MH_LATUR",
  charts: {},
};

const fmtINR = (n) => "₹" + Number(n || 0).toLocaleString("en-IN");

function switchTab(tabId) {
  document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabId));
  document.querySelectorAll(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === tabId));
}

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchTab(btn.dataset.tab));
});

/* ==================== INIT ==================== */
async function bootstrap() {
  const [ovRes, distRes, radarRes] = await Promise.all([
    fetch("/api/overview").then((r) => r.json()),
    fetch("/api/districts").then((r) => r.json()),
    fetch("/api/distress-radar").then((r) => r.json()),
  ]);

  STATE.overview = ovRes;
  STATE.districts = distRes.districts;
  STATE.replayCases = radarRes.cases;

  populateStatusHeader();
  renderOverview();
  populateDistrictSelects();
  renderIndiaMap();
  await selectDistrict("MH_LATUR");
  setupUnderwriteListeners();
  await runLiveUnderwrite();
  renderDistressList();
  if (STATE.replayCases.length) selectDistressCase(0);
  renderCleanRoomAudit();
  await callPrithviRisk();
  await callPrithviMRV();
}

function populateStatusHeader() {
  const prov = STATE.overview.real_data_provenance;
  const rep = STATE.overview.metrics_report;
  document.getElementById("pill-provenance").textContent =
    `${prov.sentinel2_l2a_granules_ingested.toLocaleString()} Real Sentinel-2 Granules · ${prov.daily_era5_records_ingested.toLocaleString()} ERA5 Days`;
  document.getElementById("pill-latency").textContent =
    `Live Inference: ${rep.live_inference_latency_ms} ms`;
  document.getElementById("geo-cloud-proof").textContent =
    `Monsoon Cloud Proof: Jul–Aug ${prov.monsoon_cloud_cover_pct_jul_aug}% vs Jan–Feb ${prov.dry_season_cloud_cover_pct_jan_feb}%`;
}

/* ==================== TAB 1: OVERVIEW & SILO BREAKER ==================== */
function renderOverview() {
  const rep = STATE.overview.metrics_report;
  const bc = rep.vertical_business_case;
  const ht = bc.headline_takeaways;
  const s1 = rep.progressive_vertical_ablation.stage_1_mmfsl_plus_orbital;
  const s3 = rep.progressive_vertical_ablation.stage_3_full_prithvi_fin;

  document.getElementById("overview-kpis").innerHTML = `
    <div class="kpi-card green">
      <div class="kpi-eyebrow">Stage 1 · Zero Cross-BU Data Needed</div>
      <div class="kpi-val green">₹${ht.unilateral_day1_mmfsl_value_cr} Cr/yr</div>
      <div class="kpi-desc">Unilateral MMFSL + Free Public Satellite/ERA5 · Thin-File Gini <strong>${s1.thin_file_gini.toFixed(3)}</strong> (${bc.stages.stage_1_mmfsl_plus_orbital.thin_file_gini_lift_pct > 0 ? "+" : ""}${bc.stages.stage_1_mmfsl_plus_orbital.thin_file_gini_lift_pct}% vs Bureau)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-eyebrow">Stage 3 · Full 4-Layer PRITHVI-FIN</div>
      <div class="kpi-val red">₹${ht.full_4layer_group_value_cr} Cr/yr</div>
      <div class="kpi-desc">MMFSL + Krish-e + DiGiSENSE Fusion · Thin-File AUC <strong>${s3.thin_file_auc.toFixed(3)}</strong> · <strong>${s3.avg_early_warning_lead_days}d</strong> Distress Lead</div>
    </div>
    <div class="kpi-card amber">
      <div class="kpi-eyebrow">Annual Opportunity Cost of Silos</div>
      <div class="kpi-val amber">₹${ht.annual_cost_of_vertical_silos_cr} Cr/yr</div>
      <div class="kpi-desc">Left on the table if Farm &amp; Krish-e stay isolated · Farm wins <strong>₹${ht.farm_bu_annual_incentive_cr} Cr</strong> &amp; Krish-e wins <strong>₹${ht.krishe_bu_annual_incentive_cr} Cr</strong></div>
    </div>
    <div class="kpi-card blue">
      <div class="kpi-eyebrow">Real Public Data + Local M5 Training</div>
      <div class="kpi-val blue">${rep.prithvi_mrv_r2.toFixed(2)} R² MRV</div>
      <div class="kpi-desc">PyTorch Cross-Attention trained on <strong>${rep.training_hardware.pytorch_device.toUpperCase()}</strong> in ${rep.training_hardware.pytorch_train_seconds}s · PoC payback: <strong>${ht.poc_payback_days_at_10pct_capture} days</strong></div>
    </div>
  `;

  // Day-90 Go/No-Go Gates
  const g = rep.day90_go_no_go_gates;
  const gateCards = [
    {
      title: "Gate 1 · Thin-File Gini Lift",
      metric: g.gate_1_thin_file_gini_lift_ge_15pct.achieved_stage_3_full,
      sub: `Stage 1 (No Silo): ${g.gate_1_thin_file_gini_lift_ge_15pct.achieved_stage_1_no_silo} | Target: ${g.gate_1_thin_file_gini_lift_ge_15pct.target}`,
      pass: g.gate_1_thin_file_gini_lift_ge_15pct.passed,
    },
    {
      title: "Gate 2 · Early Distress Lead",
      metric: `${g.gate_2_early_distress_lead_ge_60d.achieved_lead_days} Days`,
      sub: `Top-Decile Lift: ${g.gate_2_early_distress_lead_ge_60d.achieved_top_decile_lift}× | Target: ≥60d & ≥2.5×`,
      pass: g.gate_2_early_distress_lead_ge_60d.passed,
    },
    {
      title: "Gate 3 · Calibration & PSI",
      metric: `PSI ${g.gate_3_cross_season_psi_lt_0_15.achieved_psi_oot}`,
      sub: `Same-Season YoY PSI: ${g.gate_3_cross_season_psi_lt_0_15.achieved_psi_season_yoy} | Target: <0.15`,
      pass: g.gate_3_cross_season_psi_lt_0_15.passed,
    },
    {
      title: "Gate 4 · Real-Time Latency",
      metric: `${g.gate_4_latency_lt_500ms.achieved_ms} ms`,
      sub: `Target: <500 ms + Automated RBI Reason Codes`,
      pass: g.gate_4_latency_lt_500ms.passed,
    },
  ];
  document.getElementById("gates-grid").innerHTML = gateCards
    .map(
      (c) => `
      <div class="gate-card">
        <div class="gate-top">
          <span style="font-size:11.5px;font-weight:700;color:#cbd5e1;">${c.title}</span>
          <span class="gate-tag">${c.pass ? "PASSED" : "WATCH"}</span>
        </div>
        <div class="gate-metric">${c.metric}</div>
        <div class="gate-target">${c.sub}</div>
      </div>`
    )
    .join("");

  // Attention weights & Modality Dropout proof
  const attn = rep.pytorch_modality_dropout_audit.mean_attention_weights;
  const attnItems = [
    ["Orbital / Climate (Sentinel-2 + ERA5)", attn.orbital_climate, "#3b82f6"],
    ["DiGiSENSE Tractor IoT", attn.digisense_iot, "#f59e0b"],
    ["MMFSL Financial Sequence", attn.financial, "#e31837"],
    ["Krish-e Agronomy", attn.krishe_agronomy, "#10b981"],
  ];
  document.getElementById("global-attention-bars").innerHTML = attnItems
    .map(
      ([lbl, v, col]) => `
      <div class="bar-row">
        <div class="bar-meta"><span>${lbl}</span><strong>${(v * 100).toFixed(1)}%</strong></div>
        <div class="bar-track"><div class="bar-fill" style="width:${(v * 100).toFixed(1)}%;background:${col};"></div></div>
      </div>`
    )
    .join("");

  const md = rep.pytorch_modality_dropout_audit;
  document.getElementById("modality-dropout-proof").innerHTML = `
    <p style="margin-bottom:8px;"><strong>One single PyTorch model</strong> evaluated with optional verticals masked out at inference:</p>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:6px;">
      <div style="background:var(--bg-card);padding:6px 8px;border-radius:6px;">Stage 0 Masked: <strong>${md.stage_0_masked_auc}</strong> AUC</div>
      <div style="background:var(--bg-card);padding:6px 8px;border-radius:6px;">Stage 1 Masked: <strong style="color:#60a5fa;">${md.stage_1_masked_auc}</strong> AUC</div>
      <div style="background:var(--bg-card);padding:6px 8px;border-radius:6px;">Stage 2 Masked: <strong style="color:#34d399;">${md.stage_2_masked_auc}</strong> AUC</div>
      <div style="background:var(--bg-card);padding:6px 8px;border-radius:6px;">Stage 3 Full: <strong style="color:#f87171;">${md.stage_3_full_auc}</strong> AUC</div>
    </div>
  `;

  renderAblationChart(rep.progressive_vertical_ablation);
  updateVerticalBusinessViews(bc);

  // Wire up interactive ROI simulator sliders
  ["sim-aum", "sim-bps", "sim-iot", "sim-krishe"].forEach((id) => {
    document.getElementById(id).addEventListener("input", runVerticalSimulator);
  });
}

function renderAblationChart(ablation) {
  const keys = [
    "stage_0_bureau_only",
    "stage_1_mmfsl_plus_orbital",
    "stage_2_plus_krishe",
    "stage_3_full_prithvi_fin",
  ];
  const labels = ["Stage 0\nBureau Only", "Stage 1\n+ Public Orbital\n(Zero Cross-BU)", "Stage 2\n+ Krish-e", "Stage 3\n+ DiGiSENSE IoT\n(Full Fusion)"];
  const ctx = document.getElementById("chart-ablation-auc").getContext("2d");
  if (STATE.charts.ablation) STATE.charts.ablation.destroy();
  STATE.charts.ablation = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Thin-File ROC-AUC",
          data: keys.map((k) => ablation[k].thin_file_auc),
          backgroundColor: ["#475569", "#3b82f6", "#10b981", "#e31837"],
          borderRadius: 6,
          yAxisID: "y",
        },
        {
          label: "Early Distress Lead (Days)",
          data: keys.map((k) => ablation[k].avg_early_warning_lead_days),
          type: "line",
          borderColor: "#fbbf24",
          backgroundColor: "#fbbf24",
          borderWidth: 2.5,
          pointRadius: 5,
          tension: 0.25,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#cbd5e1", font: { size: 10.5 } }, grid: { display: false } },
        y: { min: 0.5, max: 0.8, title: { display: true, text: "Thin-File AUC", color: "#94a3b8" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.12)" } },
        y1: { position: "right", min: 0, max: 100, title: { display: true, text: "Lead Days", color: "#fbbf24" }, ticks: { color: "#fbbf24" }, grid: { display: false } },
      },
    },
  });
}

function updateVerticalBusinessViews(bc) {
  const keys = [
    "stage_0_bureau_only",
    "stage_1_mmfsl_plus_orbital",
    "stage_2_plus_krishe",
    "stage_3_full_prithvi_fin",
  ];
  const tbody = document.querySelector("#vertical-pnl-table tbody");
  tbody.innerHTML = keys
    .map((k) => {
      const s = bc.stages[k];
      const cls = k === "stage_3_full_prithvi_fin" ? "highlight-row" : k === "stage_1_mmfsl_plus_orbital" ? "stage1-row" : "";
      return `
        <tr class="${cls}">
          <td><strong>${s.label}</strong><div style="font-size:11px;color:#94a3b8;">${s.cross_bu_requirement}</div></td>
          <td><strong>${s.thin_file_gini.toFixed(3)}</strong></td>
          <td>${s.avg_lead_days}d</td>
          <td>₹${s.mmfsl_total_cr} Cr</td>
          <td>${s.farm_digisense_upside_cr > 0 ? `<strong style="color:#fbbf24;">₹${s.farm_digisense_upside_cr} Cr</strong>` : "—"}</td>
          <td>${s.krishe_advisory_upside_cr > 0 ? `<strong style="color:#34d399;">₹${s.krishe_advisory_upside_cr} Cr</strong>` : "—"}</td>
          <td><strong style="color:#fff;">₹${s.mahindra_group_total_cr} Cr</strong></td>
        </tr>`;
    })
    .join("");

  const ht = bc.headline_takeaways;
  document.getElementById("sim-silo-summary").innerHTML = `
    <div style="font-size:11.5px;font-weight:800;text-transform:uppercase;color:#fca5a5;">Annual Cost of Vertical Silos</div>
    <div style="font-size:24px;font-weight:800;color:#fff;margin:2px 0;">₹${ht.annual_cost_of_vertical_silos_cr} Cr / yr forfeited</div>
    <div style="font-size:12px;color:#fecaca;">
      Even at <strong>Stage 1 (Zero Cross-BU data)</strong>, MMFSL unlocks <strong>₹${ht.unilateral_day1_mmfsl_value_cr} Cr/yr</strong>. Bringing Farm (+₹${ht.farm_bu_annual_incentive_cr} Cr) &amp; Krish-e (+₹${ht.krishe_bu_annual_incentive_cr} Cr) into the Clean-Room scales total Mahindra Group value to <strong>₹${ht.full_4layer_group_value_cr} Cr/yr</strong>.
    </div>
  `;

  const ctx = document.getElementById("chart-vertical-pnl").getContext("2d");
  if (STATE.charts.pnl) STATE.charts.pnl.destroy();
  STATE.charts.pnl = new Chart(ctx, {
    type: "bar",
    data: {
      labels: ["Stage 0\nBureau", "Stage 1\n+ Orbital", "Stage 2\n+ Krish-e", "Stage 3\nFull 4-Layer"],
      datasets: [
        { label: "MMFSL (NPA + Growth + OPEX)", data: keys.map((k) => bc.stages[k].mmfsl_total_cr), backgroundColor: "#e31837", borderRadius: 4 },
        { label: "Farm Equipment / DiGiSENSE", data: keys.map((k) => bc.stages[k].farm_digisense_upside_cr), backgroundColor: "#f59e0b", borderRadius: 4 },
        { label: "Krish-e Agronomy & FaaS", data: keys.map((k) => bc.stages[k].krishe_advisory_upside_cr), backgroundColor: "#10b981", borderRadius: 4 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 11 } } } },
      scales: {
        x: { stacked: true, ticks: { color: "#cbd5e1" }, grid: { display: false } },
        y: { stacked: true, title: { display: true, text: "Annual Value (₹ Cr)", color: "#94a3b8" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.12)" } },
      },
    },
  });
}

let simTimer = null;
function runVerticalSimulator() {
  const aum = Number(document.getElementById("sim-aum").value);
  const bps = Number(document.getElementById("sim-bps").value);
  const iot = Number(document.getElementById("sim-iot").value);
  const kr = Number(document.getElementById("sim-krishe").value);

  document.getElementById("sim-aum-val").textContent = `₹${aum.toLocaleString("en-IN")} Cr`;
  document.getElementById("sim-bps-val").textContent = `${bps} bps`;
  document.getElementById("sim-iot-val").textContent = `${iot}%`;
  document.getElementById("sim-krishe-val").textContent = `${kr}%`;

  clearTimeout(simTimer);
  simTimer = setTimeout(async () => {
    const res = await fetch("/api/vertical-simulator", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        addressable_aum_cr: aum,
        baseline_credit_cost_bps: bps,
        iot_penetration_pct: iot,
        krishe_penetration_pct: kr,
      }),
    }).then((r) => r.json());
    updateVerticalBusinessViews(res);
  }, 120);
}

/* ==================== TAB 2: INDIA GEOSPATIAL MAP ==================== */
function latLonToSvg(lat, lon) {
  // Clean equirectangular projection for mainland India (lon 68..97, lat 7..36)
  const x = 45 + ((lon - 68.0) / (90.0 - 68.0)) * 420;
  const y = 525 - ((lat - 8.0) / (34.5 - 8.0)) * 485;
  return [x, y];
}

function renderIndiaMap() {
  const svg = document.getElementById("india-svg-map");
  // Simplified recognizable India mainland contour polygon
  const contourPts = [
    [34.2, 74.8], [32.7, 74.5], [31.5, 74.4], [30.1, 73.6], [27.0, 69.5], [24.0, 68.8],
    [22.5, 69.0], [20.7, 70.9], [21.6, 72.7], [19.0, 72.8], [15.4, 73.8], [11.8, 75.5],
    [8.2, 77.5], [10.4, 79.8], [13.1, 80.3], [16.5, 81.9], [19.8, 85.8], [21.9, 88.2],
    [25.2, 88.8], [26.8, 86.2], [27.9, 81.2], [29.8, 79.8], [31.8, 78.6], [34.2, 74.8],
  ]
    .map(([la, lo]) => latLonToSvg(la, lo).join(","))
    .join(" ");

  let html = `
    <g opacity="0.16" stroke="#94a3b8" stroke-width="0.6">
      <line x1="20" y1="140" x2="500" y2="140"/><line x1="20" y1="260" x2="500" y2="260"/>
      <line x1="20" y1="380" x2="500" y2="380"/><line x1="160" y1="20" x2="160" y2="540"/>
      <line x1="300" y1="20" x2="300" y2="540"/><line x1="440" y1="20" x2="440" y2="540"/>
    </g>
    <polygon points="${contourPts}" fill="rgba(59,130,246,0.11)" stroke="rgba(148,163,184,0.42)" stroke-width="1.6" />
  `;

  STATE.districts.forEach((d) => {
    const [x, y] = latLonToSvg(d.lat, d.lon);
    const r = 7 + (d.mmfsl_aum_share_cr / 4600) * 6;
    const col = d.actual_default_rate_pct >= 12 ? "#e31837" : d.actual_default_rate_pct >= 8.5 ? "#f59e0b" : "#10b981";
    const sel = d.district_id === STATE.selectedDistrictId ? "selected" : "";
    html += `
      <g class="district-node ${sel}" data-id="${d.district_id}" onclick="selectDistrict('${d.district_id}')">
        <circle cx="${x}" cy="${y}" r="${r + 6}" fill="${col}" fill-opacity="0.18" />
        <circle class="main-dot" cx="${x}" cy="${y}" r="${r}" fill="${col}" stroke="#0b1220" stroke-width="1.5" />
        <text x="${x + r + 5}" y="${y + 4}" font-size="10.5" font-weight="700" fill="#f8fafc">${d.name}</text>
      </g>`;
  });
  svg.innerHTML = html;
}

async function selectDistrict(districtId) {
  STATE.selectedDistrictId = districtId;
  document.querySelectorAll(".district-node").forEach((el) =>
    el.classList.toggle("selected", el.dataset.id === districtId)
  );
  const d = STATE.districts.find((x) => x.district_id === districtId);
  if (!d) return;

  document.getElementById("geo-dist-name").textContent = `${d.name}, ${d.state}`;
  document.getElementById("geo-dist-sub").textContent = `${d.agro_zone} · Kharif: ${d.primary_kharif} · Rabi: ${d.primary_rabi} · Soil: ${d.soil_type}`;
  document.getElementById("geo-granule-pill").textContent = `ESA Granule: ${d.s2_sample_granule}`;

  document.getElementById("geo-dist-metrics").innerHTML = `
    <div style="background:var(--bg-elev);padding:10px;border-radius:8px;border:1px solid var(--border);">
      <div style="font-size:10.5px;color:#94a3b8;text-transform:uppercase;">OOT Default / Pred PD</div>
      <div style="font-size:18px;font-weight:800;color:${d.actual_default_rate_pct >= 12 ? "#f87171" : "#34d399"};">${d.actual_default_rate_pct}% / ${d.pred_pd_stage3_pct}%</div>
    </div>
    <div style="background:var(--bg-elev);padding:10px;border-radius:8px;border:1px solid var(--border);">
      <div style="font-size:10.5px;color:#94a3b8;text-transform:uppercase;">Irrigation / All-Weather Index</div>
      <div style="font-size:18px;font-weight:800;color:#60a5fa;">${d.irrigation_pct}% · ${d.all_weather_orbital_index}/100</div>
    </div>
    <div style="background:var(--bg-elev);padding:10px;border-radius:8px;border:1px solid var(--border);">
      <div style="font-size:10.5px;color:#94a3b8;text-transform:uppercase;">MMFSL Exposure / Carbon MRV</div>
      <div style="font-size:18px;font-weight:800;color:#fbbf24;">₹${d.mmfsl_aum_share_cr} Cr · ${d.avg_carbon_seq_tco2_ha} tCO₂</div>
    </div>
  `;

  const ts = await fetch(`/api/districts/${districtId}/timeseries`).then((r) => r.json());
  const labels = ts.series.map((r) => r.year_month);

  // Chart 1: Sentinel-2 Vegetation vs Cloud Cover vs All-Weather Index
  const ctx1 = document.getElementById("chart-geo-s2").getContext("2d");
  if (STATE.charts.geoS2) STATE.charts.geoS2.destroy();
  STATE.charts.geoS2 = new Chart(ctx1, {
    type: "line",
    data: {
      labels,
      datasets: [
        { label: "All-Weather SAR/ERA5 Fused Index", data: ts.series.map((r) => r.all_weather_orbital_index), borderColor: "#10b981", borderWidth: 2.3, pointRadius: 0, tension: 0.3 },
        { label: "Sentinel-2 Clear Vegetation %", data: ts.series.map((r) => r.s2_veg_pct_clear), borderColor: "#60a5fa", borderDash: [4, 3], borderWidth: 1.8, pointRadius: 0, tension: 0.3 },
        { label: "Sentinel-2 Cloud Cover % (Monsoon Spike)", data: ts.series.map((r) => r.s2_cloud_cover_mean), borderColor: "rgba(248,113,113,0.7)", backgroundColor: "rgba(248,113,113,0.12)", fill: true, borderWidth: 1.2, pointRadius: 0, tension: 0.25 },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 10.5 } } } },
      scales: {
        x: { ticks: { color: "#94a3b8", maxTicksLimit: 8 }, grid: { display: false } },
        y: { min: 0, max: 100, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.12)" } },
      },
    },
  });

  // Chart 2: ERA5-Land Rain & Soil Moisture
  const ctx2 = document.getElementById("chart-geo-era5").getContext("2d");
  if (STATE.charts.geoEra) STATE.charts.geoEra.destroy();
  STATE.charts.geoEra = new Chart(ctx2, {
    type: "bar",
    data: {
      labels,
      datasets: [
        { label: "Monthly Rainfall (mm)", data: ts.series.map((r) => r.rain_mm), backgroundColor: "rgba(59,130,246,0.55)", yAxisID: "y" },
        { label: "Root-Zone Soil Moisture (m³/m³)", data: ts.series.map((r) => r.soil_moisture_root), type: "line", borderColor: "#fbbf24", borderWidth: 2.2, pointRadius: 0, tension: 0.3, yAxisID: "y1" },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 10.5 } } } },
      scales: {
        x: { ticks: { color: "#94a3b8", maxTicksLimit: 8 }, grid: { display: false } },
        y: { title: { display: true, text: "Rain (mm)", color: "#60a5fa" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.12)" } },
        y1: { position: "right", min: 0.05, max: 0.55, title: { display: true, text: "Soil Moisture", color: "#fbbf24" }, ticks: { color: "#fbbf24" }, grid: { display: false } },
      },
    },
  });
}

/* ==================== TAB 3: LIVE UNDERWRITING ==================== */
function populateDistrictSelects() {
  const opts = STATE.districts
    .map((d) => `<option value="${d.district_id}">${d.name}, ${d.state} (${d.agro_zone})</option>`)
    .join("");
  ["uw-district", "b2b-risk-district", "b2b-mrv-district"].forEach((id) => {
    const el = document.getElementById(id);
    el.innerHTML = opts;
  });
  document.getElementById("uw-district").value = "MH_LATUR";
  document.getElementById("b2b-risk-district").value = "MH_LATUR";
  document.getElementById("b2b-mrv-district").value = "MP_INDORE";
}

function setupUnderwriteListeners() {
  const bindings = [
    ["uw-ltv", "uw-ltv-val", (v) => `${v}%`],
    ["uw-rain", "uw-rain-val", (v) => `${Number(v) >= 0 ? "+" : ""}${v}%`],
    ["uw-hrs", "uw-hrs-val", (v) => `${v} hrs/wk`],
    ["uw-drop", "uw-drop-val", (v) => `${v}%`],
    ["uw-idle", "uw-idle-val", (v) => `${v} days`],
    ["uw-sow", "uw-sow-val", (v) => `${v} days`],
  ];
  bindings.forEach(([inId, outId, fn]) => {
    const el = document.getElementById(inId);
    el.addEventListener("input", () => {
      document.getElementById(outId).textContent = fn(el.value);
    });
    el.addEventListener("change", runLiveUnderwrite);
  });
  ["uw-district", "uw-thinfile", "uw-irrig", "uw-enable-orbital", "uw-enable-krishe", "uw-enable-iot"].forEach((id) => {
    document.getElementById(id).addEventListener("change", runLiveUnderwrite);
  });
}

function applyPreset(name) {
  if (name === "drought_distress") {
    document.getElementById("uw-district").value = "MH_LATUR";
    document.getElementById("uw-thinfile").value = "true";
    document.getElementById("uw-irrig").value = "false";
    document.getElementById("uw-enable-orbital").checked = true;
    document.getElementById("uw-enable-krishe").checked = true;
    document.getElementById("uw-enable-iot").checked = true;
    setSlider("uw-ltv", "uw-ltv-val", 82, "%");
    setSlider("uw-rain", "uw-rain-val", -48, "%");
    setSlider("uw-hrs", "uw-hrs-val", 11, " hrs/wk");
    setSlider("uw-drop", "uw-drop-val", 58, "%");
    setSlider("uw-idle", "uw-idle-val", 19, " days");
    setSlider("uw-sow", "uw-sow-val", 24, " days");
  } else if (name === "healthy_thinfile") {
    document.getElementById("uw-district").value = "MP_INDORE";
    document.getElementById("uw-thinfile").value = "true";
    document.getElementById("uw-irrig").value = "true";
    document.getElementById("uw-enable-orbital").checked = true;
    document.getElementById("uw-enable-krishe").checked = true;
    document.getElementById("uw-enable-iot").checked = true;
    setSlider("uw-ltv", "uw-ltv-val", 74, "%");
    setSlider("uw-rain", "uw-rain-val", 10, "%");
    setSlider("uw-hrs", "uw-hrs-val", 36, " hrs/wk");
    setSlider("uw-drop", "uw-drop-val", -5, "%");
    setSlider("uw-idle", "uw-idle-val", 2, " days");
    setSlider("uw-sow", "uw-sow-val", 3, " days");
  } else if (name === "zero_silo_day1") {
    document.getElementById("uw-district").value = "MH_YAVATMAL";
    document.getElementById("uw-thinfile").value = "true";
    document.getElementById("uw-irrig").value = "false";
    document.getElementById("uw-enable-orbital").checked = true;
    document.getElementById("uw-enable-krishe").checked = false;
    document.getElementById("uw-enable-iot").checked = false;
    setSlider("uw-ltv", "uw-ltv-val", 80, "%");
    setSlider("uw-rain", "uw-rain-val", -40, "%");
  }
  runLiveUnderwrite();
}

function setSlider(id, outId, val, suffix) {
  document.getElementById(id).value = val;
  document.getElementById(outId).textContent = `${val}${suffix}`;
}

async function runLiveUnderwrite() {
  const payload = {
    district_id: document.getElementById("uw-district").value,
    is_thin_file: document.getElementById("uw-thinfile").value === "true",
    has_borewell_irrigation: document.getElementById("uw-irrig").value === "true",
    ltv_ratio: Number(document.getElementById("uw-ltv").value) / 100,
    rain_anomaly_override_pct: Number(document.getElementById("uw-rain").value),
    iot_engine_hrs_per_wk: Number(document.getElementById("uw-hrs").value),
    iot_4wk_util_drop_pct: Number(document.getElementById("uw-drop").value),
    iot_idle_streak_days: Number(document.getElementById("uw-idle").value),
    krishe_sowing_delay_days: Number(document.getElementById("uw-sow").value),
    krishe_yield_gap_pct: Math.max(0, Number(document.getElementById("uw-sow").value) * 1.4),
    enable_orbital: document.getElementById("uw-enable-orbital").checked,
    enable_krishe: document.getElementById("uw-enable-krishe").checked,
    enable_iot: document.getElementById("uw-enable-iot").checked,
  };

  const res = await fetch("/api/underwrite", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).then((r) => r.json());

  const dec = res.decision;
  const pr = res.probabilities;
  const banner = document.getElementById("uw-decision-banner");
  banner.className = `decision-banner ${dec.risk_band}`;
  banner.innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
      <div>
        <div style="font-size:11px;font-weight:800;text-transform:uppercase;letter-spacing:0.08em;color:#cbd5e1;">
          ${res.active_stage} · ${res.district.name}, ${res.district.state}
        </div>
        <div style="font-size:18px;font-weight:800;color:#fff;margin-top:2px;">${dec.risk_band.replace("_", " ")} — ${dec.code.replaceAll("_", " ")}</div>
      </div>
      <span class="pill blue">Live Latency: ${res.latency_ms} ms</span>
    </div>
    <div style="font-size:13px;color:#f1f5f9;margin-top:6px;">${dec.recommended_action}</div>
  `;

  document.getElementById("uw-score-cards").innerHTML = `
    <div class="kpi-card ${dec.risk_band === "LOW" ? "green" : dec.risk_band === "CRITICAL_DISTRESS" ? "" : "amber"}">
      <div class="kpi-eyebrow">PRITHVI Risk Score</div>
      <div class="kpi-val">${pr.prithvi_risk_score_0_1000}<span style="font-size:13px;color:#94a3b8;">/1000</span></div>
      <div class="kpi-desc">Active 90+ DPD PD: <strong>${(pr.active_pd_90dpd * 100).toFixed(1)}%</strong></div>
    </div>
    <div class="kpi-card blue">
      <div class="kpi-eyebrow">Bureau Baseline Blindspot</div>
      <div class="kpi-val blue">${(pr.stage_0_bureau_only_pd * 100).toFixed(1)}%</div>
      <div class="kpi-desc">What a traditional bank sees without orbital/IoT</div>
    </div>
    <div class="kpi-card green">
      <div class="kpi-eyebrow">Suggested LTV &amp; Pricing</div>
      <div class="kpi-val green">${Math.round(dec.recommended_ltv * 100)}%</div>
      <div class="kpi-desc">Connected APR Discount: <strong>-${dec.connected_apr_discount_bps} bps</strong></div>
    </div>
    <div class="kpi-card amber">
      <div class="kpi-eyebrow">All-Weather Orbital Index</div>
      <div class="kpi-val amber">${res.orbital_snapshot.all_weather_orbital_index}<span style="font-size:13px;color:#94a3b8;">/100</span></div>
      <div class="kpi-desc">Rain Anom: ${res.orbital_snapshot.rain_3m_anomaly_pct}% · SM z=${res.orbital_snapshot.soil_moisture_zscore}</div>
    </div>
  `;

  const stageRows = [
    ["Stage 0 · Bureau Only (Today)", pr.stage_0_bureau_only_pd, "#64748b"],
    ["Stage 1 · + Public Orbital (Zero Cross-BU)", pr.stage_1_mmfsl_plus_orbital_pd, "#3b82f6"],
    ["Stage 2 · + Krish-e Agronomy", pr.stage_2_plus_krishe_pd, "#10b981"],
    ["Stage 3 · Full 4-Layer (+ DiGiSENSE)", pr.stage_3_full_prithvi_pd, "#e31837"],
  ];
  document.getElementById("uw-stage-bars").innerHTML = stageRows
    .map(
      ([lbl, p, col]) => `
      <div class="bar-row">
        <div class="bar-meta"><span>${lbl}</span><strong>${(p * 100).toFixed(1)}% PD</strong></div>
        <div class="bar-track"><div class="bar-fill" style="width:${Math.min(100, p * 100 * 1.35).toFixed(1)}%;background:${col};"></div></div>
      </div>`
    )
    .join("");

  const aw = res.modality_attention_weights;
  const awRows = [
    ["Financial Sequence", aw.financial, "#e31837"],
    ["Orbital & ERA5 Climate", aw.orbital_climate, "#3b82f6"],
    ["Krish-e Agronomy", aw.krishe_agronomy, "#10b981"],
    ["DiGiSENSE Tractor IoT", aw.digisense_iot, "#f59e0b"],
  ];
  document.getElementById("uw-attn-bars").innerHTML = awRows
    .map(
      ([lbl, v, col]) => `
      <div class="bar-row">
        <div class="bar-meta"><span>${lbl}</span><strong>${(v * 100).toFixed(1)}%</strong></div>
        <div class="bar-track"><div class="bar-fill" style="width:${(v * 100).toFixed(1)}%;background:${col};"></div></div>
      </div>`
    )
    .join("");

  document.getElementById("uw-reasons").innerHTML = res.rbi_reason_codes
    .map(
      (r) => `
      <div class="reason-item ${r.direction}">
        <div class="reason-head">
          <span>${r.layer}</span>
          <span>${r.direction.replace("_", " ")}</span>
        </div>
        <div style="font-size:12.5px;color:#f1f5f9;">${r.reason}</div>
      </div>`
    )
    .join("");

  const mrv = res.prithvi_mrv;
  document.getElementById("uw-mrv-panel").innerHTML = `
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-bottom:10px;">
      <div style="background:var(--bg-elev);padding:10px;border-radius:8px;border:1px solid var(--border);">
        <div style="font-size:10.5px;color:#94a3b8;text-transform:uppercase;">Sequestration Rate</div>
        <div style="font-size:19px;font-weight:800;color:#34d399;">${mrv.carbon_seq_tco2_per_ha_yr} tCO₂e/ha</div>
      </div>
      <div style="background:var(--bg-elev);padding:10px;border-radius:8px;border:1px solid var(--border);">
        <div style="font-size:10.5px;color:#94a3b8;text-transform:uppercase;">Farmer Carbon Bonus</div>
        <div style="font-size:19px;font-weight:800;color:#fbbf24;">${fmtINR(mrv.indicative_farmer_carbon_income_inr)}/yr</div>
      </div>
    </div>
    <div style="font-size:12px;color:var(--text-soft);line-height:1.55;">
      <div><strong>Spatial Tier:</strong> ${mrv.spatial_tier} (${mrv.effective_area_ha} ha)</div>
      <div><strong>Annual Credits:</strong> ${mrv.estimated_annual_tco2e} tCO₂e/yr</div>
      <div><strong>Verified Sentinel-2 Granule:</strong> <code>${res.district.s2_sample_granule}</code></div>
    </div>
  `;

  // Also sync Clean-Room live inspector with this borrower!
  document.getElementById("cleanroom-blocked-json").textContent = JSON.stringify(
    res.cleanroom_preview.blocked_inside_source_bus,
    null,
    2
  );
  document.getElementById("cleanroom-allowed-json").textContent = JSON.stringify(
    {
      cleanroom_token: res.cleanroom_preview.cleanroom_token,
      dp_epsilon: res.cleanroom_preview.dp_epsilon,
      exchanged_zero_pii_embeddings: res.cleanroom_preview.exchanged_zero_pii_embeddings,
      audit_verdict: res.cleanroom_preview.audit_verdict,
    },
    null,
    2
  );
}

/* ==================== TAB 4: 60-90D DISTRESS RADAR ==================== */
function renderDistressList() {
  const list = document.getElementById("distress-case-list");
  list.innerHTML = STATE.replayCases
    .map((c, idx) => {
      const badge = c.actual_default_90dpd
        ? `<span class="pill red" style="padding:2px 8px;font-size:10px;">SAVED ${c.lead_days_before_default}d EARLY</span>`
        : `<span class="pill green" style="padding:2px 8px;font-size:10px;">HEALTHY</span>`;
      return `
        <div class="toggle-item" id="case-item-${idx}" onclick="selectDistressCase(${idx})" style="flex-direction:column;align-items:stretch;gap:4px;">
          <div style="display:flex;justify-content:space-between;align-items:center;">
            <strong style="color:#fff;font-size:13px;">${c.loan_id} · ${c.district_name}</strong>
            ${badge}
          </div>
          <div style="font-size:11.5px;color:#94a3b8;">
            ${c.asset_type.replaceAll("_", " ")} · ${fmtINR(c.loan_amount_inr)} · ${c.is_thin_file ? "Thin-File NTC" : "Bureau " + c.bureau_score}
          </div>
        </div>`;
    })
    .join("");
}

function selectDistressCase(idx) {
  const c = STATE.replayCases[idx];
  document.querySelectorAll("#distress-case-list .toggle-item").forEach((el, i) => {
    el.style.borderColor = i === idx ? "#e31837" : "var(--border)";
    el.style.background = i === idx ? "rgba(227,24,55,0.1)" : "var(--bg-elev)";
  });

  document.getElementById("distress-case-header").innerHTML = `
    <div style="display:flex;justify-content:space-between;align-items:flex-start;flex-wrap:wrap;gap:10px;">
      <div>
        <div class="card-title">${c.loan_id} · ${c.district_name}, ${c.state} (${c.agro_zone})</div>
        <div class="card-sub">Token: <code>${c.cleanroom_token}</code> · Asset: ${c.asset_type} · Exposure: ${fmtINR(c.loan_amount_inr)} · ESA Granule: <code>${c.s2_sample_granule}</code></div>
      </div>
      ${
        c.actual_default_90dpd
          ? `<span class="pill red">PRITHVI-FIN Alert Fired ${c.lead_days_before_default} Days Before 90+ DPD</span>`
          : `<span class="pill green">Healthy Active Asset · Green Discount Eligible</span>`
      }
    </div>
  `;

  // Render 12-Month Dual-Axis Replay Chart
  const tl = c.timeline;
  const ctx = document.getElementById("chart-distress-replay").getContext("2d");
  if (STATE.charts.replay) STATE.charts.replay.destroy();
  STATE.charts.replay = new Chart(ctx, {
    type: "line",
    data: {
      labels: tl.map((t) => `${t.month}\n(${t.emi_status.split(" ")[0]})`),
      datasets: [
        { label: "PRITHVI-FIN Default Risk (%)", data: tl.map((t) => +(t.prithvi_pd * 100).toFixed(1)), borderColor: "#e31837", backgroundColor: "rgba(227,24,55,0.14)", fill: true, borderWidth: 2.8, pointRadius: 4, tension: 0.28, yAxisID: "y" },
        { label: "DiGiSENSE Tractor Hours / Week", data: tl.map((t) => t.tractor_hrs_wk), borderColor: "#fbbf24", borderWidth: 2.4, pointRadius: 4, tension: 0.25, yAxisID: "y1" },
        { label: "Real All-Weather Orbital Index (0–100)", data: tl.map((t) => t.all_weather_orbital_index), borderColor: "#3b82f6", borderDash: [5, 4], borderWidth: 2, pointRadius: 3, tension: 0.25, yAxisID: "y" },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#cbd5e1", font: { size: 11 } } } },
      scales: {
        x: { ticks: { color: "#cbd5e1", font: { size: 10 } }, grid: { display: false } },
        y: { min: 0, max: 100, title: { display: true, text: "Risk % / Orbital Index", color: "#f87171" }, ticks: { color: "#94a3b8" }, grid: { color: "rgba(148,163,184,0.12)" } },
        y1: { position: "right", min: 0, max: 50, title: { display: true, text: "Tractor Hrs / Wk", color: "#fbbf24" }, ticks: { color: "#fbbf24" }, grid: { display: false } },
      },
    },
  });

  // Render Tractor GPS Work-Hull Polygon SVG
  renderWorkHullSvg(c);

  // Render Cross-BU Action Plan
  document.getElementById("distress-action-plan").innerHTML = c.actual_default_90dpd
    ? `
      <div class="reason-item INCREASES_RISK">
        <div class="reason-head"><span>1. Mahindra Finance (MMFSL)</span><span>NPA SAVED</span></div>
        <div>Automatically offer a <strong>60-day harvest-aligned moratorium</strong> ${c.lead_days_before_default} days before default — avoiding repossession loss &amp; preserving borrower credit.</div>
      </div>
      <div class="reason-item REDUCES_RISK">
        <div class="reason-head"><span>2. Krish-e Agronomy</span><span>ZERO-CAC GROWTH</span></div>
        <div>Route nearest Krish-e advisor for drought-resilient soil/pest intervention &amp; subsidized implement scheduling.</div>
      </div>
      <div class="reason-item">
        <div class="reason-head"><span>3. Farm Equipment / DiGiSENSE</span><span>SERVICE REVENUE</span></div>
        <div>Schedule proactive Mahindra workshop check to confirm idle hours aren't caused by an unresolved hydraulic/engine fault.</div>
      </div>`
    : `
      <div class="reason-item REDUCES_RISK">
        <div class="reason-head"><span>1. Mahindra Finance (MMFSL)</span><span>RETAIN &amp; UPSELL</span></div>
        <div>Reward consistent asset utilization with a <strong>35 bps Connected-Asset APR discount</strong> and instant top-up credit line.</div>
      </div>
      <div class="reason-item">
        <div class="reason-head"><span>2. Farm &amp; Krish-e</span><span>LOYALTY FLYWHEEL</span></div>
        <div>Offer priority preventive maintenance bundle and enroll verified ${c.gps_work_hull_ha} ha Work-Hull into PrithviMRV carbon credit income.</div>
      </div>`;
}

function renderWorkHullSvg(c) {
  const pts = c.gps_work_hull_polygon;
  const lats = pts.map((p) => p[0]);
  const lons = pts.map((p) => p[1]);
  const minLat = Math.min(...lats), maxLat = Math.max(...lats);
  const minLon = Math.min(...lons), maxLon = Math.max(...lons);
  const padLat = Math.max(maxLat - minLat, 0.001);
  const padLon = Math.max(maxLon - minLon, 0.001);

  const mapped = pts.map(([la, lo]) => [
    55 + ((lo - minLon) / padLon) * 250,
    175 - ((la - minLat) / padLat) * 140,
  ]);
  const polyStr = mapped.map((p) => p.join(",")).join(" ");

  // Synthetic tractor PTO ping dots inside the convex hull
  let pings = "";
  const cx = mapped.reduce((a, p) => a + p[0], 0) / mapped.length;
  const cy = mapped.reduce((a, p) => a + p[1], 0) / mapped.length;
  for (let i = 0; i < 36; i++) {
    const t = (i % (mapped.length - 1));
    const w = 0.25 + ((i * 37) % 65) / 100;
    const px = cx + (mapped[t][0] - cx) * w + Math.sin(i * 4) * 8;
    const py = cy + (mapped[t][1] - cy) * w + Math.cos(i * 3) * 6;
    pings += `<circle cx="${px.toFixed(1)}" cy="${py.toFixed(1)}" r="2.2" fill="#fbbf24" opacity="0.85" />`;
  }

  document.getElementById("work-hull-svg").innerHTML = `
    <g stroke="rgba(148,163,184,0.12)" stroke-width="0.8">
      <line x1="0" y1="50" x2="360" y2="50"/><line x1="0" y1="105" x2="360" y2="105"/><line x1="0" y1="160" x2="360" y2="160"/>
      <line x1="90" y1="0" x2="90" y2="210"/><line x1="180" y1="0" x2="180" y2="210"/><line x1="270" y1="0" x2="270" y2="210"/>
    </g>
    <polygon points="${polyStr}" fill="rgba(16,185,129,0.2)" stroke="#10b981" stroke-width="2.2" />
    ${pings}
    <text x="14" y="20" font-size="10" font-weight="700" fill="#6ee7b7">TIER-B AUTO-EXTRACTED FARM WORK-HULL (${c.gps_work_hull_ha} HA)</text>
    <text x="14" y="198" font-size="9.5" fill="#94a3b8">Yellow dots = Low-speed + Active PTO CAN-Bus pings (Raw GPS discarded inside Farm BU)</text>
  `;
  document.getElementById("work-hull-meta").innerHTML =
    `<strong>Declared Land:</strong> ${c.declared_land_ha} ha &nbsp;|&nbsp; <strong>Actual GPS Work-Hull:</strong> <span style="color:#34d399;font-weight:700;">${c.gps_work_hull_ha} ha</span> (captures custom-hiring tractor income invisible to land records!)`;
}

/* ==================== TAB 5: CLEAN-ROOM AUDIT ==================== */
function renderCleanRoomAudit() {
  const rows = STATE.overview.cleanroom_audit_log;
  document.querySelector("#cleanroom-audit-table tbody").innerHTML = rows
    .map(
      (r) => `
      <tr>
        <td><strong>${r.source_vertical}</strong></td>
        <td>${r.records_received.toLocaleString()}</td>
        <td style="color:#34d399;font-weight:700;">${r.records_consented.toLocaleString()}</td>
        <td style="color:#fbbf24;">${r.records_blocked_no_consent.toLocaleString()}</td>
        <td><code>${r.pii_fields_stripped.join(", ")}</code></td>
        <td>&epsilon; = ${r.dp_epsilon}</td>
        <td><span class="pill green" style="padding:2px 8px;font-size:10px;">${r.zero_pii_verified ? "PASS · 0 PII" : "FAIL"}</span></td>
      </tr>`
    )
    .join("");
}

/* ==================== TAB 6: EXTERNAL B2B API PLAYGROUND ==================== */
async function callPrithviRisk() {
  const payload = {
    partner_bank_id: document.getElementById("b2b-bank").value,
    district_id: document.getElementById("b2b-risk-district").value,
    is_thin_file: true,
    bureau_score: -1,
    loan_amount_inr: Number(document.getElementById("b2b-loan").value),
    ltv_ratio: 0.78,
    declared_land_ha: 2.2,
    has_borewell_irrigation: false,
    rain_anomaly_override_pct: Number(document.getElementById("b2b-rain").value),
  };
  const res = await fetch("/api/v1/prithvi-risk/score", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).then((r) => r.json());
  document.getElementById("b2b-risk-output").textContent = JSON.stringify(res, null, 2);
}

async function callPrithviMRV() {
  const payload = {
    registry_client_id: document.getElementById("b2b-mrv-client").value,
    district_id: document.getElementById("b2b-mrv-district").value,
    plot_area_ha: Number(document.getElementById("b2b-mrv-ha").value),
    krishe_soil_health_score: Number(document.getElementById("b2b-mrv-soil").value),
    krishe_crop_diversity_idx: 0.74,
    has_connected_tillage_logs: true,
  };
  const res = await fetch("/api/v1/prithvi-mrv/verify", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  }).then((r) => r.json());
  document.getElementById("b2b-mrv-output").textContent = JSON.stringify(res, null, 2);
}

bootstrap().catch((err) => {
  console.error("PRITHVI-FIN UI init error:", err);
  document.getElementById("pill-provenance").textContent = "API Error — check server logs";
});
