const FIELD_GROUPS = [
  {
    title: "1. Ngữ cảnh chuyến đi",
    fields: ["destination", "passenger", "weather", "temperature", "time"],
  },
  {
    title: "2. Mã giảm giá & Khoảng cách",
    fields: ["coupon", "expiration", "toCoupon_GEQ15min", "toCoupon_GEQ25min", "direction_same"],
  },
  {
    title: "3. Hồ sơ khách hàng",
    fields: ["gender", "age", "maritalStatus", "has_children", "education", "occupation", "income"],
  },
  {
    title: "4. Thói quen ghé thăm (lần/tháng)",
    fields: ["Bar", "CoffeeHouse", "CarryAway", "RestaurantLessThan20", "Restaurant20To50"],
  },
];

const FIELD_LABELS = {
  destination: "Điểm đến (destination)",
  passenger: "Người đi cùng (passenger)",
  weather: "Thời tiết (weather)",
  temperature: "Nhiệt độ °F (temperature)",
  time: "Khung giờ (time)",
  coupon: "Loại mã giảm giá (coupon)",
  expiration: "Thời hạn mã (expiration)",
  toCoupon_GEQ15min: "Cách ≥ 15 phút",
  toCoupon_GEQ25min: "Cách ≥ 25 phút",
  direction_same: "Cùng hướng di chuyển",
  gender: "Giới tính (gender)",
  age: "Độ tuổi (age)",
  maritalStatus: "Tình trạng hôn nhân",
  has_children: "Có con nhỏ",
  education: "Trình độ học vấn",
  occupation: "Nghề nghiệp (occupation)",
  income: "Thu nhập năm (income)",
  Bar: "Tần suất đi Bar",
  CoffeeHouse: "Tần suất đi Coffee House",
  CarryAway: "Tần suất mua mang đi (CarryAway)",
  RestaurantLessThan20: "Nhà hàng <$20",
  Restaurant20To50: "Nhà hàng $20–$50",
};

const BINARY_LABELS = {
  0: "0 — Không",
  1: "1 — Có",
};

const state = {
  schema: null,
  presets: [],
  optThreshold: 0.41,
  lastSingleProb: null,
  lastSingleSignals: [],
  lastSingleLatency: null,
  csvText: "",
  csvFilename: "",
  csvResponse: null,
};

const $ = (sel) => document.querySelector(sel);

function fmtPct(val, digits = 1) {
  return `${(val * 100).toFixed(digits)}%`;
}

function fmtNum(val, digits = 4) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return "—";
  return Number(val).toFixed(digits);
}

/* ==================== TABS ==================== */
function initTabs() {
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".tab").forEach((b) => {
        b.classList.toggle("active", b === btn);
        b.setAttribute("aria-selected", String(b === btn));
      });
      document.querySelectorAll(".tab-panel").forEach((p) => {
        p.classList.toggle("active", p.id === `tab-${target}`);
      });
    });
  });
}

/* ==================== MANUAL FORM ==================== */
function buildManualForm(schema, presets) {
  const form = $("#manual-form");
  form.innerHTML = "";
  const features = schema.features;
  const defaultValues = presets[0]?.values || {};

  FIELD_GROUPS.forEach((group) => {
    const block = document.createElement("div");
    block.className = "form-group-block";

    const h = document.createElement("h3");
    h.className = "group-label";
    h.textContent = group.title;
    block.appendChild(h);

    const grid = document.createElement("div");
    grid.className = "fields-grid";

    group.fields.forEach((key) => {
      const spec = features[key];
      if (!spec) return;

      const wrap = document.createElement("div");
      wrap.className = "field";

      const lbl = document.createElement("label");
      lbl.htmlFor = `f-${key}`;
      lbl.textContent = FIELD_LABELS[key] || key;
      wrap.appendChild(lbl);

      const sel = document.createElement("select");
      sel.id = `f-${key}`;
      sel.name = key;
      sel.dataset.dtype = spec.dtype;

      if (spec.nullable) {
        const optEmpty = document.createElement("option");
        optEmpty.value = "";
        optEmpty.textContent = "(Để trống — Tự điền mode)";
        sel.appendChild(optEmpty);
      }

      const isBinary =
        spec.dtype === "int" &&
        spec.allowed_values.length === 2 &&
        spec.allowed_values[0] === 0 &&
        spec.allowed_values[1] === 1;

      spec.allowed_values.forEach((val) => {
        const opt = document.createElement("option");
        opt.value = String(val);
        opt.textContent = isBinary ? BINARY_LABELS[val] : String(val);
        sel.appendChild(opt);
      });

      const initVal = defaultValues[key] !== undefined ? defaultValues[key] : spec.example;
      sel.value = initVal === null ? "" : String(initVal);

      wrap.appendChild(sel);
      grid.appendChild(wrap);
    });

    block.appendChild(grid);
    form.appendChild(block);
  });

  // Preset buttons
  const presetBox = $("#preset-buttons");
  presetBox.innerHTML = "";
  presets.forEach((p, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = `chip ${idx === 0 ? "active" : ""}`;
    btn.textContent = p.name;
    btn.title = p.description;
    btn.addEventListener("click", () => {
      presetBox.querySelectorAll(".chip").forEach((c) => c.classList.remove("active"));
      btn.classList.add("active");
      applyPreset(p.values);
      runManualPredict();
    });
    presetBox.appendChild(btn);
  });
}

function applyPreset(values) {
  Object.entries(values).forEach(([k, v]) => {
    const el = $(`#f-${k}`);
    if (el) el.value = v === null ? "" : String(v);
  });
}

function collectManualFeatures() {
  const features = {};
  document.querySelectorAll("#manual-form select").forEach((el) => {
    const raw = el.value;
    if (raw === "") {
      features[el.name] = null;
    } else if (el.dataset.dtype === "int") {
      features[el.name] = Number(raw);
    } else {
      features[el.name] = raw;
    }
  });
  return features;
}

function renderManualResult(prob, threshold, signals, latencyMs) {
  const accepted = prob >= threshold;
  const pct = (prob * 100).toFixed(1);
  const thPct = (threshold * 100).toFixed(0);
  const box = $("#manual-result-box");

  box.innerHTML = `
    <div class="result-status-row">
      <div>
        <div class="prob-big">${pct}%</div>
        <div class="mono-muted">Xác suất chấp nhận P(Y = 1)</div>
      </div>
      <span class="badge ${accepted ? "badge-accept" : "badge-reject"}">
        ${accepted ? "Chấp nhận (Y = 1)" : "Từ chối (Y = 0)"}
      </span>
    </div>
    <div class="prob-bar-wrap" aria-label="Thanh xác suất">
      <div class="prob-bar-fill ${accepted ? "accept" : "reject"}" style="width: ${Math.min(100, Math.max(0, prob * 100))}%"></div>
      <div class="prob-threshold-tick" style="left: ${thPct}%" title="Ngưỡng quyết định ${threshold.toFixed(2)}"></div>
    </div>
    <div class="prob-sub-row">
      <span>Từ chối: ${((1 - prob) * 100).toFixed(1)}%</span>
      <span>Ngưỡng: ${threshold.toFixed(2)}</span>
    </div>
  `;

  $("#manual-latency").textContent = latencyMs !== null ? `${latencyMs} ms` : "";

  const sigBox = $("#manual-signals-box");
  const sigList = $("#manual-signals-list");
  if (signals && signals.length > 0) {
    sigList.innerHTML = signals.map((s) => `<li>${s}</li>`).join("");
    sigBox.classList.remove("hidden");
  } else {
    sigBox.classList.add("hidden");
  }
}

async function runManualPredict() {
  const errEl = $("#manual-error");
  errEl.classList.add("hidden");
  const threshold = Number($("#manual-threshold").value);

  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ features: collectManualFeatures(), threshold }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Không thể thực hiện dự đoán.");
    }
    state.lastSingleProb = data.probability_accept;
    state.lastSingleSignals = data.signals || [];
    state.lastSingleLatency = data.inference_ms;
    renderManualResult(data.probability_accept, data.threshold_used, data.signals, data.inference_ms);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  }
}

/* ==================== CSV UPLOAD ==================== */
function initCsvHandlers() {
  const dropzone = $("#csv-dropzone");
  const fileInput = $("#csv-file-input");

  const handleFile = (file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      state.csvText = String(reader.result || "");
      state.csvFilename = file.name;
      $("#csv-filename").textContent = `Đã chọn: ${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
      $("#btn-run-csv").disabled = false;
      runCsvPredict();
    };
    reader.readAsText(file, "UTF-8");
  };

  fileInput.addEventListener("change", (e) => handleFile(e.target.files[0]));

  ["dragenter", "dragover"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.add("dragover");
    })
  );
  ["dragleave", "drop"].forEach((ev) =>
    dropzone.addEventListener(ev, (e) => {
      e.preventDefault();
      dropzone.classList.remove("dragover");
    })
  );
  dropzone.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) handleFile(f);
  });

  $("#btn-run-csv").addEventListener("click", runCsvPredict);
  $("#csv-filter").addEventListener("change", () => {
    if (state.csvResponse) renderCsvTable(state.csvResponse);
  });
  $("#btn-download-csv").addEventListener("click", () => {
    if (!state.csvResponse) return;
    const blob = new Blob(["\uFEFF" + state.csvResponse.csv_output], {
      type: "text/csv;charset=utf-8;",
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `du_doan_${state.csvFilename || "coupon.csv"}`;
    a.click();
    URL.revokeObjectURL(url);
  });
}

async function runCsvPredict() {
  if (!state.csvText) return;
  const errEl = $("#csv-error");
  errEl.classList.add("hidden");
  const threshold = Number($("#csv-threshold").value);

  const btn = $("#btn-run-csv");
  btn.disabled = true;
  btn.textContent = "Đang dự đoán…";

  try {
    const res = await fetch("/api/predict-csv", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        csv_text: state.csvText,
        filename: state.csvFilename,
        threshold,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.detail || "Không thể xử lý file CSV.");
    }
    state.csvResponse = data;
    renderCsvResults(data);
  } catch (err) {
    errEl.textContent = err.message;
    errEl.classList.remove("hidden");
  } finally {
    btn.disabled = false;
    btn.textContent = "Chạy dự đoán CSV";
  }
}

function renderCsvResults(data) {
  $("#csv-results-area").classList.remove("hidden");
  const s = data.summary;

  $("#csv-summary-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Tổng số dòng</div>
      <div class="kpi-val">${s.total_rows.toLocaleString("vi-VN")}</div>
      <div class="kpi-sub">Thời gian xử lý: ${s.inference_ms} ms</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Dự đoán Chấp nhận (Y=1)</div>
      <div class="kpi-val" style="color: var(--accent)">${s.accepted_count.toLocaleString("vi-VN")}</div>
      <div class="kpi-sub">Chiếm ${s.accept_rate.toFixed(1)}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Dự đoán Từ chối (Y=0)</div>
      <div class="kpi-val" style="color: var(--negative)">${s.rejected_count.toLocaleString("vi-VN")}</div>
      <div class="kpi-sub">Chiếm ${(100 - s.accept_rate).toFixed(1)}%</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Xác suất P(Y=1) TB</div>
      <div class="kpi-val">${fmtPct(s.avg_probability, 1)}</div>
      <div class="kpi-sub">Ngưỡng đang dùng: ${s.threshold_used.toFixed(2)}</div>
    </div>
  `;

  // Độ đo trực tiếp nếu có nhãn Y
  const liveCard = $("#csv-live-metrics-card");
  if (data.live_metrics) {
    const m = data.live_metrics;
    const cm = m.confusion_matrix;
    liveCard.classList.remove("hidden");
    $("#csv-live-metrics-sub").textContent = `Đánh giá trực tiếp trên ${m.evaluated_rows.toLocaleString("vi-VN")} dòng có nhãn Y (ngưỡng ${s.threshold_used.toFixed(2)})`;
    $("#csv-live-kpis").innerHTML = `
      <div class="kpi-card soft"><div class="kpi-label">Accuracy</div><div class="kpi-val">${fmtNum(m.accuracy)}</div></div>
      <div class="kpi-card soft"><div class="kpi-label">Precision</div><div class="kpi-val">${fmtNum(m.precision)}</div></div>
      <div class="kpi-card soft"><div class="kpi-label">Recall</div><div class="kpi-val">${fmtNum(m.recall)}</div></div>
      <div class="kpi-card soft"><div class="kpi-label">F1-Score</div><div class="kpi-val" style="color: var(--accent)">${fmtNum(m.f1_score)}</div></div>
      <div class="kpi-card soft"><div class="kpi-label">ROC-AUC</div><div class="kpi-val">${fmtNum(m.roc_auc)}</div></div>
    `;
    $("#csv-confusion-matrix").innerHTML = `
      <div class="mini-label" style="text-align:center;margin-bottom:6px">Confusion Matrix</div>
      <div class="cm-grid">
        <div></div><div class="cm-hdr">Dự đoán 0</div><div class="cm-hdr">Dự đoán 1</div>
        <div class="cm-hdr">Thực tế 0</div>
        <div class="cm-cell cm-good">TN: ${cm.tn}</div>
        <div class="cm-cell cm-err">FP: ${cm.fp}</div>
        <div class="cm-hdr">Thực tế 1</div>
        <div class="cm-cell cm-err">FN: ${cm.fn}</div>
        <div class="cm-cell cm-good">TP: ${cm.tp}</div>
      </div>
    `;
  } else {
    liveCard.classList.add("hidden");
  }

  // Histogram phân bố xác suất
  const maxBin = Math.max(1, ...data.prob_distribution.map((b) => b.count));
  const thIdx = Math.floor(s.threshold_used * 10);
  $("#csv-dist-note").textContent = `Cột màu xanh: xác suất ≥ ngưỡng ${s.threshold_used.toFixed(2)}`;
  $("#csv-prob-hist").innerHTML = data.prob_distribution
    .map((b, i) => {
      const h = Math.round((b.count / maxBin) * 78);
      return `
        <div class="hist-col">
          <div class="hist-count">${b.count}</div>
          <div class="hist-bar ${i >= thIdx ? "above-th" : ""}" style="height: ${Math.max(3, h)}px"></div>
          <div class="hist-label">${b.range}</div>
        </div>
      `;
    })
    .join("");

  renderCsvTable(data);
}

function renderCsvTable(data) {
  const filterVal = $("#csv-filter").value;
  let rows = data.preview_rows;
  if (filterVal !== "all") {
    rows = rows.filter((r) => String(r.Predicted_Y) === filterVal);
  }
  const truncNote = data.preview_truncated ? " (hiển thị tối đa 200 dòng đầu; tải CSV để xem toàn bộ)" : "";
  $("#csv-table-note").textContent = `Hiển thị ${rows.length} dòng${truncNote}`;

  const cols = ["_row", ...data.preview_columns];
  const colNames = {
    _row: "#",
    coupon: "Coupon",
    expiration: "Hạn",
    destination: "Điểm đến",
    passenger: "Đi cùng",
    weather: "Thời tiết",
    time: "Giờ",
    age: "Tuổi",
    Y: "Nhãn thật Y",
    Prob_Y1: "P(Y=1)",
    Predicted_Y: "Dự đoán",
    Predicted_Label: "Kết luận",
  };

  const thead = `<thead><tr>${cols
    .map((c) => `<th class="${["Prob_Y1", "Y", "Predicted_Y"].includes(c) ? "num" : ""}">${colNames[c] || c}</th>`)
    .join("")}</tr></thead>`;

  const tbody = `<tbody>${rows
    .map((r) => {
      const cells = cols
        .map((c) => {
          const val = r[c];
          if (c === "Prob_Y1") return `<td class="num">${fmtPct(val, 1)}</td>`;
          if (c === "Predicted_Label") {
            const cls = r.Predicted_Y === 1 ? "badge-accept" : "badge-reject";
            return `<td><span class="badge ${cls}">${val}</span></td>`;
          }
          if (["Y", "Predicted_Y"].includes(c)) {
            return `<td class="num">${val === null || val === undefined ? "—" : val}</td>`;
          }
          return `<td>${val === null || val === undefined ? "—" : val}</td>`;
        })
        .join("");
      return `<tr>${cells}</tr>`;
    })
    .join("")}</tbody>`;

  $("#csv-preview-table").innerHTML = thead + tbody;
}

/* ==================== METRICS TAB ==================== */
function renderSimpleTable(tableSel, rows, columns, highlightFn = null) {
  const thead = `<thead><tr>${columns
    .map((c) => `<th class="${c.num ? "num" : ""}">${c.label}</th>`)
    .join("")}</tr></thead>`;
  const tbody = `<tbody>${rows
    .map((r) => {
      const hl = highlightFn && highlightFn(r) ? ' class="row-highlight"' : "";
      const tds = columns
        .map((c) => {
          const v = c.format ? c.format(r[c.key], r) : r[c.key] ?? "—";
          return `<td class="${c.num ? "num" : ""}">${v}</td>`;
        })
        .join("");
      return `<tr${hl}>${tds}</tr>`;
    })
    .join("")}</tbody>`;
  $(tableSel).innerHTML = thead + tbody;
}

async function loadMetricsTab() {
  const res = await fetch("/api/metrics");
  const data = await res.json();
  const meta = data.model_metadata || {};
  const cv = meta.cv_metrics_groupkfold || {};
  const hold = meta.holdout_metrics_unseen_users || {};
  const thOpt = data.tuned_selection?.threshold_comparison_holdout?.optimal_f1;

  // Sidebar compact KPIs (Tab 1)
  $("#sidebar-model-kpis").innerHTML = `
    <div class="mini-kpi">
      <div class="mini-kpi-label">GroupKFold CV AUC</div>
      <div class="mini-kpi-val">${fmtNum(cv.CV_ROC_AUC_Mean)} ± ${fmtNum(cv.CV_ROC_AUC_Std, 3)}</div>
    </div>
    <div class="mini-kpi">
      <div class="mini-kpi-label">Holdout ROC-AUC</div>
      <div class="mini-kpi-val">${fmtNum(hold.Holdout_ROC_AUC)}</div>
    </div>
    <div class="mini-kpi">
      <div class="mini-kpi-label">Holdout F1 (@${meta.optimal_threshold_f1})</div>
      <div class="mini-kpi-val">${fmtNum(thOpt ? thOpt.f1 : hold.Holdout_F1)}</div>
    </div>
    <div class="mini-kpi">
      <div class="mini-kpi-label">Overfit Gap (AUC)</div>
      <div class="mini-kpi-val">${fmtNum(hold.Holdout_Gap_AUC)}</div>
    </div>
  `;

  // Top 4 KPIs (Tab 3)
  $("#metrics-top-kpis").innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">GroupKFold CV ROC-AUC</div>
      <div class="kpi-val" style="color: var(--accent)">${fmtNum(cv.CV_ROC_AUC_Mean)}</div>
      <div class="kpi-sub">± ${fmtNum(cv.CV_ROC_AUC_Std)} · 5-fold khách mới</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Holdout Test ROC-AUC</div>
      <div class="kpi-val">${fmtNum(hold.Holdout_ROC_AUC)}</div>
      <div class="kpi-sub">Accuracy ${fmtNum(hold.Holdout_Accuracy)} · 114 khách mới</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Holdout F1 (Ngưỡng ${meta.optimal_threshold_f1})</div>
      <div class="kpi-val">${fmtNum(thOpt ? thOpt.f1 : hold.Holdout_F1)}</div>
      <div class="kpi-sub">Mặc định 0.50: ${fmtNum(hold.Holdout_F1)} · Recall ${fmtNum(thOpt?.recall)}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Holdout Overfit Gap</div>
      <div class="kpi-val">${fmtNum(hold.Holdout_Gap_AUC)}</div>
      <div class="kpi-sub">Đã giảm từ 0.1961 sau tinh chỉnh</div>
    </div>
  `;

  // Bảng Group Split vs Random Split (lọc CV_5_Fold + Holdout)
  renderSimpleTable(
    "#table-group-split",
    data.group_split_comparison,
    [
      { key: "Protocol", label: "Giao thức" },
      { key: "Split_Type", label: "Cách chia" },
      { key: "Model", label: "Mô hình" },
      { key: "Overlap_Users_Mean", label: "Trùng user", num: true, format: (v) => Number(v).toFixed(1) },
      { key: "Accuracy (mean±std)", label: "Accuracy (mean±std)", num: true },
      { key: "F1 (mean±std)", label: "F1 (mean±std)", num: true },
      { key: "ROC_AUC (mean±std)", label: "ROC-AUC (mean±std)", num: true },
      { key: "Gap_AUC_Mean", label: "Gap AUC", num: true, format: (v) => fmtNum(v) },
    ],
    (r) => String(r.Split_Type).includes("Group") && r.Protocol === "CV_5_Fold"
  );

  // Bảng Trước & Sau tinh chỉnh
  renderSimpleTable(
    "#table-tuning",
    data.hyperparameter_tuning,
    [
      { key: "Model", label: "Mô hình" },
      { key: "Stage", label: "Giai đoạn" },
      {
        key: "CV_ROC_AUC_Mean",
        label: "GroupKFold CV AUC",
        num: true,
        format: (v, r) => `${fmtNum(v)} ± ${fmtNum(r.CV_ROC_AUC_Std)}`,
      },
      { key: "CV_F1_Mean", label: "CV F1", num: true, format: (v) => fmtNum(v) },
      { key: "Holdout_ROC_AUC", label: "Holdout AUC", num: true, format: (v) => fmtNum(v) },
      { key: "Holdout_Gap_AUC", label: "Gap AUC", num: true, format: (v) => fmtNum(v) },
      {
        key: "Gap_Reduction_vs_Default",
        label: "Giảm Gap",
        num: true,
        format: (v, r) => (r.Stage === "Default" ? "—" : `−${fmtNum(v)}`),
      },
    ],
    (r) => r.Stage === "Tuned"
  );

  // Bảng 5-Fold CV theo kịch bản
  renderSimpleTable(
    "#table-cv-scenarios",
    data.cv_scenario_comparison,
    [
      { key: "CV_Scheme", label: "Giao thức CV" },
      { key: "Scenario", label: "Kịch bản tiền xử lý" },
      { key: "Best_Model_In_Scenario", label: "Mô hình tốt nhất" },
      {
        key: "Best_AUC_Mean",
        label: "Best AUC (mean±std)",
        num: true,
        format: (v, r) => `${fmtNum(v)} ± ${fmtNum(r.Best_AUC_Std)}`,
      },
      { key: "Scenario_Mean_AUC_All10", label: "TB 10 mô hình", num: true, format: (v) => fmtNum(v) },
      { key: "Comparison_vs_Top", label: "Đánh giá theo quy tắc std" },
    ],
    (r) => r.CV_Scheme === "GroupKFold_5"
  );

  // Biểu đồ trực quan
  $("#metrics-figures").innerHTML = data.figures
    .map(
      (f) => `
      <div class="fig-item" data-url="${f.url}" data-title="${f.title}">
        <img src="${f.url}" alt="${f.title}" loading="lazy" />
        <div class="fig-cap">${f.title}</div>
      </div>
    `
    )
    .join("");

  document.querySelectorAll(".fig-item").forEach((el) => {
    el.addEventListener("click", () => {
      $("#lightbox-img").src = el.dataset.url;
      $("#lightbox-cap").textContent = el.dataset.title;
      $("#lightbox").classList.remove("hidden");
    });
  });

  // Metadata
  const env = meta.environment || {};
  $("#model-metadata-box").innerHTML = `
    <div class="meta-item"><strong>Mô hình đóng gói</strong>${meta.model_name || "—"} (Tuned)</div>
    <div class="meta-item"><strong>Tiêu chí chọn</strong>${meta.selected_by || "—"}</div>
    <div class="meta-item"><strong>Refit toàn tập</strong>${meta.refit_on_full_data ? `Có (${Number(meta.full_data_rows).toLocaleString("vi-VN")} dòng)` : "Không"}</div>
    <div class="meta-item"><strong>Siêu tham số tối ưu</strong><code>${JSON.stringify(meta.best_params || {})}</code></div>
    <div class="meta-item"><strong>Môi trường</strong>Python ${env.python || "—"} · sklearn ${env.scikit_learn || "—"} · XGBoost ${env.xgboost || "—"}</div>
    <div class="meta-item"><strong>Thời điểm đóng gói</strong>${meta.trained_at || "—"}</div>
  `;
}

/* ==================== THRESHOLD CONTROLS ==================== */
function bindThresholdControls() {
  const mSlider = $("#manual-threshold");
  const mVal = $("#manual-threshold-val");
  const updateManualTh = (v) => {
    const val = Number(v);
    mSlider.value = val.toFixed(2);
    mVal.textContent = val.toFixed(2);
    if (state.lastSingleProb !== null) {
      renderManualResult(state.lastSingleProb, val, state.lastSingleSignals, state.lastSingleLatency);
    }
  };
  mSlider.addEventListener("input", (e) => updateManualTh(e.target.value));
  $("#manual-th-opt").addEventListener("click", () => updateManualTh(state.optThreshold));
  $("#manual-th-def").addEventListener("click", () => updateManualTh(0.5));

  const cSlider = $("#csv-threshold");
  const cVal = $("#csv-threshold-val");
  const updateCsvTh = (v, rerun = true) => {
    const val = Number(v);
    cSlider.value = val.toFixed(2);
    cVal.textContent = val.toFixed(2);
    if (rerun && state.csvText) runCsvPredict();
  };
  cSlider.addEventListener("input", (e) => {
    cVal.textContent = Number(e.target.value).toFixed(2);
  });
  cSlider.addEventListener("change", (e) => updateCsvTh(e.target.value, true));
  $("#csv-th-opt").addEventListener("click", () => updateCsvTh(state.optThreshold, true));
  $("#csv-th-def").addEventListener("click", () => updateCsvTh(0.5, true));
}

/* ==================== BOOTSTRAP ==================== */
async function init() {
  initTabs();
  initCsvHandlers();

  $("#lightbox-close").addEventListener("click", () => $("#lightbox").classList.add("hidden"));
  $("#lightbox").addEventListener("click", (e) => {
    if (e.target.id === "lightbox") $("#lightbox").classList.add("hidden");
  });

  const schemaRes = await fetch("/api/schema");
  const payload = await schemaRes.json();
  state.schema = payload.schema;
  state.presets = payload.presets;

  const meta = state.schema.model_metadata || {};
  state.optThreshold = Number(meta.optimal_threshold_f1 ?? 0.41);

  $("#header-model-pill").textContent =
    `${meta.model_name || "Model"} · GroupKFold CV AUC ${fmtNum(meta.cv_metrics_groupkfold?.CV_ROC_AUC_Mean, 3)}`;

  $("#manual-threshold").value = state.optThreshold.toFixed(2);
  $("#manual-threshold-val").textContent = state.optThreshold.toFixed(2);
  $("#manual-th-opt").textContent = `${state.optThreshold.toFixed(2)} · Tối ưu F1`;
  $("#csv-threshold").value = state.optThreshold.toFixed(2);
  $("#csv-threshold-val").textContent = state.optThreshold.toFixed(2);
  $("#csv-th-opt").textContent = `${state.optThreshold.toFixed(2)} · Tối ưu F1`;

  buildManualForm(state.schema, state.presets);
  bindThresholdControls();

  $("#manual-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runManualPredict();
  });
  $("#btn-reset").addEventListener("click", () => {
    if (state.presets[0]) {
      applyPreset(state.presets[0].values);
      runManualPredict();
    }
  });

  await Promise.all([runManualPredict(), loadMetricsTab()]);
}

init().catch((err) => {
  console.error(err);
  $("#header-model-pill").textContent = "Lỗi kết nối API";
});
