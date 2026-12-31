# Distribution Intelligence & Inventory Optimization Engine

An AI-driven demand forecasting, constrained linear optimization, 3D dark-store slotting, and camera-free phantom inventory detection platform for perishable quick-commerce (FMCG) supply chains—presented through the **Belagavi Operations Control Tower**.

---

## Architecture

1. **Module 00 — Macro Distribution (`src/data_pipeline/`, `src/forecasting/`, `src/optimization/`)**
   - **Data & Feature Pipeline**: Generates/ingests daily SKU-store sales, batch-level warehouse inventory with expiry dates, and logistics matrices; engineers strictly backward-shifted lag and rolling features (zero data leakage).
   - **Forecasting Layer**: Modular `BaseForecaster` interface powered by a global `XGBRegressor` with chronological train/test splits and recursive 7-day horizon forecasting.
   - **Risk Engine & FEFO-LP Solver (`PuLP`)**: Computes Days of Cover to flag stockout and expiry risks, then optimizes warehouse-to-store batch shipments while enforcing First-Expired, First-Out (FEFO) ordering, route/storage capacities, and shelf-life feasibility.
2. **Module 01 — Meso Dark-Store Slotting (`app/isometric_twin.py`, `app/rack_views.py`, `app/mfc_preview.py`)**
   - Models each dark-store MFC as `4 racks × 6 tiers × 2 bays` (48 bins) with heavy-item floor rules, single-SKU purity, look-alike separation, and overflow-safe put-away into `TOP_OVERFLOW` bins.
3. **Module 02 — Micro Phantom Inventory Detection (`src/phantom_detection/`)**
   - Camera-free ghost-stock detection using Poisson zero-sale survival (`P₀ = e^(-λt)`), calibrated LightGBM + IsolationForest + SHAP explainability, revenue-at-risk cycle-count queues, and closed-loop `AUDIT_HOLD` bin locks.
4. **What-If Simulator & Control Tower UI (`src/simulation/`, `app/dashboard.py`, `app/phantom_dashboard.py`)**
   - Interactive 5-page Streamlit + Plotly Control Tower (*System Overview*, *Belagavi Network*, *2.5D Dark Store Twin*, *Phantom Radar*, *Forecasts & Benchmarks*) to stress-test demand spikes, hub outages, and freight cost changes against a naive baseline.

---

## Benchmark Results

### Module 1 — FEFO LP vs. Naive Baseline
| KPI | FEFO LP | Naive Baseline | Delta |
| :--- | :---: | :---: | :---: |
| **Total Objective Cost** | 3,076,756 | 3,229,794 | **-153,038** |
| **Fill Rate (%)** | 63.01% | 61.93% | **+1.08 pts** |
| **Expiry Waste Units** | 553 | 1,777 | **-1,224 (-68.9%)** |
| **Expired in Transit** | **0** | 3,539 | **-3,539 (-100%)** |

### Module 2 — Phantom Inventory Detection (Hold-Out Window)
| Model | Precision@K | Recall@K | PR-AUC | MTTD (h) | Audit Effort Reduction |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (calibrated)** | 0.291 | 0.855 | 0.795 | 18.172 | 7.143% |
| **IsolationForest (unsupervised)** | 0.269 | 0.791 | 0.515 | 18.935 | 7.143% |
| **Blind sequential cycle count** | 0.089 | 0.234 | 0.064 | 38.220 | 0.000% |

---

## Local Project Setup

### Prerequisites
- **Python 3.12+**
- **[`uv`](https://docs.astral.sh/uv/)** package manager
- **Git**

### 1. Clone the Repository
```bash
git clone https://github.com/kalpeshraikar777/cbp1.git
cd cbp1
```
*(Make sure your working directory contains `pyproject.toml`, `config.yaml`, `src/`, and `app/`.)*

### 2. Install Dependencies
```bash
uv sync
```

### 3. Launch the Web App (Quick Start)
Pre-generated `.parquet` datasets and outputs are already included under `data/`, so you can launch the Control Tower immediately:

```bash
uv run streamlit run app/dashboard.py
```
Open **http://localhost:8501** in your browser.

To also run the standalone **Phantom Audit Console** on a second port:
```bash
uv run streamlit run app/phantom_dashboard.py --server.port 8502
```
Open **http://localhost:8502** in your browser.

---

## Re-Running the Full Data & ML Pipelines (Optional)

If you want to regenerate all raw data, forecasts, optimization plans, and phantom risk outputs from scratch:

### Module 1 — Forecasting & FEFO Optimization
**Linux / macOS:**
```bash
PYTHONPATH=. uv run python -m src.data_pipeline.generator
PYTHONPATH=. uv run python -m src.data_pipeline.preprocessor
PYTHONPATH=. uv run python -m src.forecasting.xgboost_model
PYTHONPATH=. uv run python -m src.optimization.risk_engine
PYTHONPATH=. uv run python -m src.optimization.lp_optimizer
```

**Windows (PowerShell):**
```powershell
$env:PYTHONPATH = "."
uv run python -m src.data_pipeline.generator
uv run python -m src.data_pipeline.preprocessor
uv run python -m src.forecasting.xgboost_model
uv run python -m src.optimization.risk_engine
uv run python -m src.optimization.lp_optimizer
```

### Module 2 — Phantom Inventory Detection
```bash
PYTHONPATH=. uv run python -m src.phantom_detection.run_pipeline
```
*(On Windows PowerShell, reuse `$env:PYTHONPATH = "."` before running `uv run python -m src.phantom_detection.run_pipeline`.)*

---

## Running Tests

```bash
uv run pytest -v
```

---

## Project Structure

```text
├── .streamlit/config.toml        # Streamlit theme configuration
├── app/
│   ├── assets/                   # Blended page background images
│   ├── belagavi_metadata.py      # Hub, dark-store, and FMCG product mappings
│   ├── dashboard.py              # Main 5-page Belagavi Operations Control Tower
│   ├── isometric_twin.py         # 2.5D isometric dark-store floorplan & inspector
│   ├── mfc_preview.py            # Module 1/2 contract loader & put-away router
│   ├── phantom_dashboard.py      # Standalone Phantom Audit Console
│   ├── rack_views.py             # 4-rack front elevation & 3D Plotly isometric view
│   └── styles.css                # Control Tower stylesheet & typography
├── data/
│   ├── raw/                      # Sales history, inventory, transport matrix, pick logs
│   ├── processed/                # Engineered features, forecasts, SHAP & model scores
│   └── outputs/                  # Dispatch plans, risk tables, cycle-count queues
├── src/
│   ├── data_pipeline/            # Synthetic generator & leakage-free feature preprocessor
│   ├── forecasting/              # BaseForecaster interface & XGBoost model
│   ├── optimization/             # Risk engine, PuLP FEFO-LP solver, naive baseline
│   ├── phantom_detection/        # Pick simulator, survival features, LightGBM + SHAP
│   └── simulation/               # What-If scenario runner & cost breakdown
├── tests/                        # Pytest suites for Phases 1–4 and Phantom Detection
├── config.yaml                   # All paths, hyperparameters, and LP weights
└── pyproject.toml                # Python dependencies & uv build config
```
