/**
 * main.js — CreditAI Frontend Logic
 * Multi-step form, prediction API calls, metrics dashboard, plot viewer
 */

/* ── State ─────────────────────────────────────────────────────────── */
let currentStep  = 1;
const TOTAL_STEPS = 3;

const FIELD_LABELS = {
  Gender:         "Gender",
  Age:            "Age",
  Married:        "Marital Status",
  Citizen:        "Citizenship",
  DriversLicense: "Driver's License",
  Ethnicity:      "Ethnicity",
  Income:         "Annual Income ($)",
  Debt:           "Total Debt ($)",
  CreditScore:    "Credit Score",
  YearsEmployed:  "Years Employed",
  Employed:       "Currently Employed",
  BankCustomer:   "Bank Customer",
  PriorDefault:   "Prior Default",
  EducationLevel: "Education Level",
  ZipCode:        "Zip Code"
};

const MODEL_COLORS = {
  "Logistic Regression": "#6C63FF",
  "Decision Tree":       "#FF6584",
  "Random Forest":       "#43D9AD",
  "XGBoost":             "#FFB347"
};

/* ── Init ──────────────────────────────────────────────────────────── */
document.addEventListener("DOMContentLoaded", () => {
  loadModelName();
  loadMetrics();
  initCreditScoreBar();
  initPlotTabs();
  loadPlots();

  document.getElementById("credit-form")
    .addEventListener("submit", handleSubmit);
});

/* ── Load model name in nav ────────────────────────────────────────── */
async function loadModelName() {
  try {
    const res  = await fetch("/metrics");
    const data = await res.json();
    if (data && !data.error) {
      const names = Object.keys(data);
      // best = highest roc_auc
      const best = names.reduce((a, b) =>
        data[a].roc_auc > data[b].roc_auc ? a : b
      );
      document.getElementById("nav-model-name").textContent = best;
    }
  } catch {
    document.getElementById("nav-model-name").textContent = "Not Trained";
  }
}

/* ── Multi-step form navigation ────────────────────────────────────── */
function nextStep(step) {
  if (step === 2 && !validateStep(1)) return;
  if (step === 3 && !validateStep(2)) return;

  if (step === 3) buildReview();

  showStep(step);
}

function prevStep(step) {
  showStep(step);
}

function showStep(step) {
  document.querySelectorAll(".form-step").forEach(el => el.classList.remove("active"));
  document.getElementById(`step-${step}`).classList.add("active");

  // Update step indicators
  for (let i = 1; i <= TOTAL_STEPS; i++) {
    const ind = document.getElementById(`step-ind-${i}`);
    ind.classList.remove("active", "done");
    if (i < step)  ind.classList.add("done");
    if (i === step) ind.classList.add("active");

    // Checkmark for done steps
    if (i < step) {
      ind.querySelector(".step-circle").innerHTML =
        `<svg width="14" height="14" viewBox="0 0 14 14" fill="none">
           <path d="M2 7l4 4 6-7" stroke="#43D9AD" stroke-width="2" stroke-linecap="round"/>
         </svg>`;
    } else {
      ind.querySelector(".step-circle").textContent = i;
    }
  }

  currentStep = step;
  window.scrollTo({ top: document.getElementById("predict-section").offsetTop - 80, behavior: "smooth" });
}

/* ── Validation ────────────────────────────────────────────────────── */
function validateStep(step) {
  const stepEl = document.getElementById(`step-${step}`);
  const inputs = stepEl.querySelectorAll("[required]");
  let valid = true;

  inputs.forEach(input => {
    input.style.borderColor = "";
    if (!input.value.trim()) {
      input.style.borderColor = "#FF6584";
      input.style.boxShadow   = "0 0 0 3px rgba(255, 101, 132, 0.15)";
      valid = false;
      input.addEventListener("input", () => {
        input.style.borderColor = "";
        input.style.boxShadow   = "";
      }, { once: true });
    }
  });

  if (!valid) {
    stepEl.animate([
      { transform: "translateX(-6px)" },
      { transform: "translateX(6px)" },
      { transform: "translateX(-4px)" },
      { transform: "translateX(0)" }
    ], { duration: 250, easing: "ease" });
  }

  return valid;
}

/* ── Review panel ──────────────────────────────────────────────────── */
function buildReview() {
  const grid = document.getElementById("review-grid");
  grid.innerHTML = "";
  const form = document.getElementById("credit-form");
  const data = new FormData(form);

  Object.entries(FIELD_LABELS).forEach(([field, label]) => {
    const val = data.get(field) || "—";
    grid.innerHTML += `
      <div class="review-item">
        <div class="r-label">${label}</div>
        <div class="r-value">${val}</div>
      </div>`;
  });
}

/* ── Credit score live bar ─────────────────────────────────────────── */
function initCreditScoreBar() {
  const input = document.getElementById("CreditScore");
  const fill  = document.getElementById("score-fill");
  if (!input || !fill) return;

  input.addEventListener("input", () => {
    const pct = Math.min(100, Math.max(0, (input.value / 850) * 100));
    fill.style.width = `${pct}%`;
  });
}

/* ── Form submit ───────────────────────────────────────────────────── */
async function handleSubmit(e) {
  e.preventDefault();

  const submitBtn  = document.getElementById("submit-btn");
  const btnText    = submitBtn.querySelector(".btn-text");
  const btnLoading = submitBtn.querySelector(".btn-loading");

  btnText.classList.add("hidden");
  btnLoading.classList.remove("hidden");
  submitBtn.disabled = true;

  try {
    const form    = document.getElementById("credit-form");
    const rawData = new FormData(form);
    const payload = {};

    rawData.forEach((val, key) => {
      payload[key] = isNaN(val) || val === "" ? val : Number(val);
    });

    const res  = await fetch("/predict", {
      method:  "POST",
      headers: { "Content-Type": "application/json" },
      body:    JSON.stringify(payload)
    });

    const result = await res.json();
    if (result.error) throw new Error(result.error);

    showResult(result);
  } catch (err) {
    showError(err.message);
  } finally {
    btnText.classList.remove("hidden");
    btnLoading.classList.add("hidden");
    submitBtn.disabled = false;
  }
}

/* ── Result modal ──────────────────────────────────────────────────── */
function showResult(result) {
  const modal   = document.getElementById("result-modal");
  const card    = document.getElementById("modal-card");
  const icon    = document.getElementById("modal-icon");
  const title   = document.getElementById("modal-title");
  const sub     = document.getElementById("modal-sub");
  const details = document.getElementById("modal-details");

  card.classList.remove("modal-approved", "modal-rejected");

  if (result.approved) {
    card.classList.add("modal-approved");
    icon.textContent  = "✅";
    title.textContent = "Application Approved!";
    sub.textContent   = "The applicant meets the credit criteria based on the AI model's evaluation.";
  } else {
    card.classList.add("modal-rejected");
    icon.textContent  = "❌";
    title.textContent = "Application Rejected";
    sub.textContent   = "The applicant does not meet the credit criteria based on the AI model's evaluation.";
  }

  // Confidence ring animation
  const confidence = result.confidence || 0;
  animateRing(confidence, result.approved);

  // Detail chips
  details.innerHTML = `
    <div class="detail-chip">
      <strong>${result.confidence}%</strong>
      Confidence
    </div>
    <div class="detail-chip">
      <strong>${result.model_used}</strong>
      Model Used
    </div>
    <div class="detail-chip">
      <strong>${result.approved ? "Approved" : "Rejected"}</strong>
      Decision
    </div>
    <div class="detail-chip">
      <strong>${new Date().toLocaleDateString()}</strong>
      Date
    </div>
  `;

  modal.classList.remove("hidden");
  document.body.style.overflow = "hidden";
}

function animateRing(confidence, approved) {
  const ring     = document.getElementById("ring-progress");
  const label    = document.getElementById("ring-value");
  const color    = approved ? "#43D9AD" : "#FF6584";
  const circumf  = 314; // 2π × r=50
  const target   = circumf * (1 - confidence / 100);

  ring.style.stroke = color;

  let current = circumf;
  let count   = 0;
  label.textContent = "0%";

  const duration = 1000;
  const steps    = 60;
  const interval = duration / steps;

  const timer = setInterval(() => {
    count++;
    const progress = count / steps;
    const eased    = 1 - Math.pow(1 - progress, 3);

    current = circumf - (circumf - target) * eased;
    ring.style.strokeDashoffset = current;
    label.textContent = `${Math.round(confidence * eased)}%`;

    if (count >= steps) {
      clearInterval(timer);
      ring.style.strokeDashoffset = target;
      label.textContent = `${confidence}%`;
    }
  }, interval);
}

function showError(msg) {
  const modal = document.getElementById("result-modal");
  const card  = document.getElementById("modal-card");
  const icon  = document.getElementById("modal-icon");
  const title = document.getElementById("modal-title");
  const sub   = document.getElementById("modal-sub");
  const ring  = document.getElementById("ring-progress");
  const label = document.getElementById("ring-value");

  card.classList.remove("modal-approved", "modal-rejected");
  icon.textContent  = "⚠️";
  title.textContent = "Prediction Error";
  title.style.color = "#FFB347";
  sub.textContent   = msg;
  ring.style.stroke = "#FFB347";
  ring.style.strokeDashoffset = "314";
  label.textContent = "—";
  document.getElementById("modal-details").innerHTML = "";

  modal.classList.remove("hidden");
  document.body.style.overflow = "hidden";
}

function closeModal() {
  document.getElementById("result-modal").classList.add("hidden");
  document.body.style.overflow = "";
}

function resetForm() {
  closeModal();
  document.getElementById("credit-form").reset();
  document.getElementById("score-fill").style.width = "0%";
  showStep(1);
}

// Close on overlay click
document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("result-modal").addEventListener("click", e => {
    if (e.target === e.currentTarget) closeModal();
  });
});

/* ── Metrics Dashboard ─────────────────────────────────────────────── */
async function loadMetrics() {
  const grid = document.getElementById("metrics-grid");
  try {
    const res  = await fetch("/metrics");
    const data = await res.json();
    if (data.error) throw new Error(data.error);

    grid.innerHTML = "";

    // Sort by ROC-AUC descending
    const sorted = Object.entries(data).sort((a, b) => b[1].roc_auc - a[1].roc_auc);
    const best   = sorted[0][0];

    sorted.forEach(([name, metrics]) => {
      const color = MODEL_COLORS[name] || "#6C63FF";
      const isBest = name === best;

      grid.innerHTML += `
        <div class="model-card">
          <div class="model-card-header">
            <div class="model-name" style="color:${color}">${name}</div>
            ${isBest ? '<div class="model-badge">🏆 Best</div>' : ""}
          </div>
          <div class="metric-rows">
            ${["accuracy","precision","recall","f1","roc_auc"].map(m => `
              <div class="metric-row">
                <span class="metric-label">${m.charAt(0).toUpperCase()+m.slice(1).replace("_"," ")}</span>
                <div class="metric-bar-wrap">
                  <div class="metric-bar">
                    <div class="metric-bar-fill"
                         style="background:${color};opacity:0.8"
                         data-target="${metrics[m] * 100}"></div>
                  </div>
                  <span class="metric-value">${(metrics[m]*100).toFixed(1)}%</span>
                </div>
              </div>`).join("")}
          </div>
          <div style="margin-top:12px;padding-top:12px;border-top:1px solid rgba(255,255,255,0.06)">
            <span style="font-size:0.75rem;color:var(--text-muted)">
              CV ROC-AUC: ${(metrics.cv_roc_auc_mean*100).toFixed(1)}% ± ${(metrics.cv_roc_auc_std*100).toFixed(1)}%
            </span>
          </div>
        </div>`;
    });

    // Animate bars after DOM update
    requestAnimationFrame(() => {
      setTimeout(() => {
        document.querySelectorAll(".metric-bar-fill").forEach(bar => {
          bar.style.width = `${bar.dataset.target}%`;
        });
      }, 200);
    });

  } catch (err) {
    grid.innerHTML = `
      <div class="metrics-loading">
        <p style="color:var(--text-muted)">
          No metrics found. Run the training pipeline first:<br/>
          <code style="color:var(--purple-light)">python src/evaluate_models.py</code>
        </p>
      </div>`;
  }
}

/* ── Plot Viewer ────────────────────────────────────────────────────── */
function initPlotTabs() {
  document.querySelectorAll(".plot-tab").forEach(tab => {
    tab.addEventListener("click", () => {
      document.querySelectorAll(".plot-tab").forEach(t => t.classList.remove("active"));
      tab.classList.add("active");
      loadPlot(tab.dataset.plot);
    });
  });
}

async function loadPlots() {
  try {
    const res   = await fetch("/plots");
    const files = await res.json();
    if (files.length > 0) {
      loadPlot(files.includes("model_comparison.png") ? "model_comparison.png" : files[0]);
    }
  } catch { /* plots not ready yet */ }
}

function loadPlot(filename) {
  const placeholder = document.getElementById("plot-placeholder");
  const img         = document.getElementById("plot-img");

  img.src = `/static/plots/${filename}?t=${Date.now()}`;
  img.onload  = () => {
    placeholder.classList.add("hidden");
    img.classList.remove("hidden");
  };
  img.onerror = () => {
    img.classList.add("hidden");
    placeholder.classList.remove("hidden");
  };
}
