# AeroCast — Multi-Pollutant Air Quality Forecasting & Analysis

<p align="center">
  <img src="images/aerocast-overview.png" alt="AeroCast Dashboard" width="100%">
</p>

<p align="center">
  <strong>Forecasting the air we breathe — one pollutant, one horizon at a time.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11+-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/Machine%20Learning-XGBoost-orange?logo=xgboost&logoColor=white" alt="XGBoost">
  <img src="https://img.shields.io/badge/Data-CPCB%20%2B%20ERA5-green" alt="CPCB and ERA5">
  <img src="https://img.shields.io/badge/Backend-Node.js%20%2B%20Express-brightgreen?logo=node.js&logoColor=white" alt="Node.js">
  <img src="https://img.shields.io/badge/Frontend-HTML%20%7C%20CSS%20%7C%20JavaScript-yellow" alt="Frontend">
</p>

<p align="center">
  <a href="https://aerocast-l6mz.onrender.com/"><strong>Live Dashboard</strong></a>
</p>

---

## Overview

**AeroCast** is an applied machine-learning project for multi-pollutant air-quality forecasting and analysis. It generates forecasts for **seven major air pollutants across six prediction horizons**, combining historical Central Pollution Control Board (CPCB) observations with ERA5 reanalysis weather features.

The forecasting workflow uses **42 pretrained XGBoost regression models**, corresponding to seven pollutants and six forecast horizons. A Python inference notebook loads these models, validates their expected features, generates forecasts, and derives additional air-quality indicators and pollutant trends.

A Node.js/Express backend serves the exported forecast data through a REST API, while a responsive web dashboard presents the results through interactive charts, tables and analytical summaries.

<details>
<summary><strong>Important: Understanding what AeroCast actually does</strong></summary>

AeroCast produces model-based estimates from a historical dataset ending on **31 December 2025**. Its forecasts are not direct measurements, guaranteed future values, or substitutes for official air-quality bulletins.

The dashboard displays previously exported forecast results. It does not execute the Python forecasting pipeline, load the XGBoost models, or retrain anything.

The 42 pretrained models and the upstream CPCB–ERA5 data-preparation workflow were supplied by other contributors. This repository focuses on their integration and inference, forecast analysis, AQI and trend calculations, API development, and dashboard implementation.

</details>

## Key Highlights

<details>
<summary><strong>Forecasting across seven pollutants</strong></summary>

- PM2.5
- PM10
- NO2
- SO2
- CO
- O3
- NH3

</details>

<details>
<summary><strong>Six independent forecast horizons</strong></summary>

| Horizon | Prediction |
|---|---|
| +1 hour | Near-term |
| +6 hours | Short-term |
| +12 hours | Short-term |
| +24 hours | Daily |
| +48 hours | Extended |
| +72 hours | Extended |

</details>

| Capability | Implementation |
|---|---|
| Forecast models | 42 pretrained XGBoost regressors |
| Input data | CPCB observations + ERA5 weather features |
| Dataset | 657,360 rows, 15 monitoring stations |
| Forecast outputs | 7 pollutants × 6 horizons |
| AQI analysis | Indicative CPCB-breakpoint-based calculation |
| Trend analysis | Pollutant-wise forecast comparison |
| Backend | Node.js + Express REST API |
| Dashboard | HTML, CSS, JavaScript and Chart.js |

## Dashboard Preview

AeroCast provides six dashboard views designed to make multi-pollutant forecasting easier to explore.

### 1. Overview

The main dashboard presents the forecast summary, peak indicative AQI, dominant pollutant, forecast horizon and model availability.

![AeroCast Overview](images/aerocast-overview.png)

### 2. Forecast Analysis

Explore the 72-hour forecast trajectory for individual pollutants. The chart connects the latest available observation to the forecast points.

![AeroCast Forecast](images/aerocast-forecast.png)

### 3. AQI Analysis

Visualise the indicative AQI at each forecast horizon, including category classification and dominant pollutant.

![AeroCast AQI](images/aerocast-aqi.png)

### 4. Pollutant Analysis

Inspect the predicted concentrations of all seven pollutants through individual cards and a sortable forecast table.

![AeroCast Pollutants](images/aerocast-pollutants.png)

### 5. Trend Analysis

Understand the projected direction of each pollutant between the +1-hour and +72-hour forecasts.

![AeroCast Trends](images/aerocast-trends.png)

*The screenshots represent one exported forecast run for station `site_124`, originating on 31 December 2025 at 23:00 UTC.*

## System Architecture

AeroCast follows an offline forecasting and online presentation architecture. Python handles model inference and analytical processing, while Node.js/Express serves the generated outputs to the browser.

```mermaid
flowchart TD
    A["CPCB Historical Observations"] --> C["Processed Parquet Dataset"]
    B["ERA5 Reanalysis Weather Data"] --> C

    C --> D["Python Forecasting Notebook"]
    E["42 Pretrained XGBoost Models"] --> D

    D --> F["Feature Compatibility Checks"]
    F --> G["42 Independent Forecasts"]

    G --> H["AQI and Dominant Pollutant Analysis"]
    G --> I["Pollutant Trend Analysis"]

    H --> J["Forecast CSV Exports"]
    I --> J

    J --> K["Node.js / Express API"]
    K --> L["Responsive Web Dashboard"]

    L --> M["Charts, KPIs, Tables and Indicators"]
```

### Architecture workflow

1. **Data layer:** A processed Parquet dataset combines historical CPCB observations and ERA5-derived weather features.
2. **Model layer:** Forty-two pretrained XGBoost regressors are loaded in read-only mode.
3. **Feature validation:** Each model's expected feature names are checked against the available dataset columns.
4. **Inference:** The notebook generates seven pollutant forecasts at six independent horizons.
5. **Analytical layer:** Forecasts are used to calculate indicative AQI, dominant pollutants and trends.
6. **Export layer:** Results are written to three structured CSV files.
7. **Backend:** Express reads the exported files and exposes them through REST endpoints.
8. **Frontend:** The dashboard consumes the API and presents the forecast results.

**Architecture distinction:** The dashboard is a presentation layer. It does not execute Python, access the model files, or automatically regenerate forecasts. Refreshing the dashboard simply reloads the exported CSV data.

## Dataset and Data Sources

### Dataset Overview

| Attribute | Details |
|---|---|
| Geographic coverage | Delhi, India |
| Monitoring stations | 15 |
| Total observations | 657,360 |
| Historical period | 2021–2025 |
| Temporal resolution | Hourly |
| Primary data source | CPCB |
| Weather data source | ERA5 |
| Processed format | Parquet |
| Dataset filename | `PM25_MASTER_CPCB_ERA5_2021_2025.parquet` |

### CPCB — Air Quality Observations

Historical hourly pollutant concentrations and meteorological observations are sourced from the Central Pollution Control Board.

The project uses seven pollutant variables:

| Pollutant | Measurement Unit |
|---|---|
| PM2.5 | µg/m³ |
| PM10 | µg/m³ |
| NO2 | µg/m³ |
| SO2 | µg/m³ |
| CO | mg/m³ |
| O3 | µg/m³ |
| NH3 | µg/m³ |

The dataset also contains station identifiers, timestamps and meteorological observations such as air temperature, relative humidity, wind speed, rainfall, solar radiation and barometric pressure.

### ERA5 — Weather Reanalysis

ERA5 weather features are obtained through the Copernicus Climate Data Store.

The weather variables include:

- Boundary-layer height.
- 2-metre temperature.
- 2-metre dew-point temperature.
- 10-metre U-wind component.
- 10-metre V-wind component.

Additional derived features include wind speed, wind direction, temperature conversions and dew-point spread.

### Engineered Features

The forecasting workflow uses several families of engineered features:

| Feature Family | Examples |
|---|---|
| Historical observations | Pollutant and meteorological measurements |
| Weather variables | ERA5 base variables and derived quantities |
| Lag features | 1, 3, 6, 12 and 24-hour lags |
| Rolling statistics | 3, 6, 12 and 24-hour means and standard deviations |
| Change features | Historical weather-variable changes |
| Interaction features | Pollutant × boundary-layer height |
| Calendar features | Hour, month, day of year and cyclical encodings |

Lag and rolling features are computed station-wise using historical information.

**Data availability:** The processed Parquet dataset and 42 pretrained model files are not included in the GitHub repository. They must be obtained separately to reproduce the forecasting workflow.

## Machine Learning Methodology

### Model Configuration

AeroCast uses an independent-model architecture.

Instead of training one multi-output model, the forecasting system uses one XGBoost regressor for each pollutant and prediction horizon.

\[
7\ \text{pollutants} \times 6\ \text{horizons}
= 42\ \text{models}
\]

Each model predicts the concentration of one pollutant at a specific future horizon.

| Parameter | Configuration |
|---|---|
| Algorithm | XGBoost Regression |
| Objective | `reg:squarederror` |
| Number of models | 42 |
| Pollutants | 7 |
| Forecast horizons | 6 |
| Prediction target | Concentration at \(t+h\) |
| Input | Feature vector at forecast origin \(t\) |
| Negative predictions | Clipped to zero |

### Forecasting Workflow

The notebook performs the following operations:

1. Loads the processed Parquet dataset.
2. Validates timestamps, station identifiers and hourly continuity.
3. Selects a station and forecast origin.
4. Recomputes and checks selected engineered features.
5. Discovers the model files recursively.
6. Inspects each model's objective, tree count, feature count and expected feature names.
7. Checks compatibility between model inputs and the dataset.
8. Stops execution if any expected model feature is unavailable.
9. Loads the models without retraining or modifying them.
10. Generates the 42 forecasts.
11. Calculates AQI, dominant pollutants and trend indicators.
12. Exports the final CSV outputs.

### Model Compatibility Validation

A key part of the implementation is the model-feature compatibility check.

Every pretrained model stores its expected feature names. The notebook compares those names with the feature columns produced by the forecasting workflow.

This prevents inference from silently proceeding with missing or mismatched model inputs.

### Training Provenance

The 42 pretrained models were supplied by an external contributor.

A reference training script describes the following configuration:

| Parameter | Reference Configuration |
|---|---|
| Training period | 2021–2023 |
| Validation period | 2024 |
| Test period | 2025 |
| Estimator | XGBoost |
| Number of trees | 800 |
| Learning rate | 0.05 |
| Maximum depth | 8 |
| Subsample | 0.8 |
| Column subsample | 0.8 |
| Tree method | `hist` |
| Random seed | 42 |

These settings are documented from the reference script. The supplied JSON model files do not independently establish their complete training history.

**This repository demonstrates model integration and inference, not a reproduced or independently verified training run.**

## Forecast Outputs and Analytical Processing

Each execution produces three structured CSV files.

| Output File | Records | Purpose |
|---|---:|---|
| `aerocast_forecast_results.csv` | 42 | Seven pollutants across six horizons |
| `aerocast_aqi_forecast.csv` | 6 | Indicative AQI at each horizon |
| `aerocast_trend_analysis.csv` | 7 | Forecast trend for each pollutant |

### Forecast Results

Contains the station, pollutant, horizon, forecast origin, forecast time, predicted concentration and unit.

### Indicative AQI

For each horizon, the notebook calculates pollutant sub-indices using CPCB-style concentration breakpoints and identifies the highest sub-index as the indicative AQI.

The dominant pollutant is the pollutant associated with that highest sub-index.

### Trend Analysis

Trend classification compares the +1-hour and +72-hour forecasts.

| Trend | Interpretation |
|---|---|
| Increasing | Forecast concentration rises |
| Decreasing | Forecast concentration falls |
| Approximately stable | Change remains within the configured tolerance |

The default stability tolerance is ±5%.

## Evaluation and Performance

AeroCast includes an optional historical inference comparison in the forecasting notebook.

However, **no verified model-performance metrics are currently published in this repository**.

The existence of a reference training script with a 2025 test period does not independently prove that the supplied model files were trained exclusively on data before 2025.

### Historical Inference Comparison

The notebook can calculate:

| Metric | Purpose |
|---|---|
| MAE | Mean Absolute Error |
| RMSE | Root Mean Squared Error |
| R² | Coefficient of Determination |
| Persistence MAE | Error from predicting the current value |
| MAE Gain vs Persistence | Comparison with the persistence baseline |

The optional evaluation workflow uses:

- Evaluation origins every six hours.
- All available stations.
- Evaluation start: `2025-01-01` UTC.
- Actual target: same-station measurement at \(t+h\).
- Six forecast horizons for all seven pollutants.

The output is saved as:

`evaluation/aerocast_historical_inference_comparison.csv`

This should be described as a **historical inference comparison**, not a certified held-out test, unless the original model training period is independently confirmed.

MAE and RMSE retain the concentration unit of their respective pollutant, so their absolute values should not be compared directly across different pollutants.

No claim is made that XGBoost outperforms another algorithm, as a verified comparative benchmark is not included.

## Indicative AQI Calculation

The AQI presented in AeroCast is an **indicative index**, calculated using CPCB-style pollutant concentration breakpoints.

It is not an official CPCB AQI measurement.

### Calculation

For a concentration \(C\) within a breakpoint interval:

\[
I_p =
\frac{I_{hi}-I_{lo}}{BP_{hi}-BP_{lo}}
(C-BP_{lo})+I_{lo}
\]

The overall indicative AQI is:

\[
AQI = \max(I_p)
\]

where \(I_p\) is the pollutant sub-index.

### AQI Categories

| Category | AQI Range |
|---|---:|
| Good | 0–50 |
| Satisfactory | 51–100 |
| Moderately Polluted | 101–200 |
| Poor | 201–300 |
| Very Poor | 301–400 |
| Severe | 401–500 |

The implementation includes breakpoint tables for PM2.5, PM10, NO2, SO2, CO, O3 and NH3.

### Important Calculation Limitations

Official CPCB AQI calculations use prescribed averaging periods:

- 24-hour averages for PM2.5, PM10, NO2, SO2 and NH3.
- 8-hour maximum moving averages for CO and O3.

AeroCast predicts concentrations at individual hourly horizons. Those hourly forecasts cannot be treated as the prescribed 24-hour or 8-hour averages.

Additional implementation rules include:

- At least three pollutant sub-indices must be available.
- At least one of PM2.5 or PM10 must be available.
- The open-ended Severe breakpoint is extrapolated using the width of the preceding band and capped at 500.
- The headline AQI represents the peak across the six forecast horizons.

Consequently, the dashboard's AQI should be interpreted as an analytical indicator, not an official air-quality bulletin or a regulatory/public-health measurement.

## Technology Stack

| Layer | Technologies |
|---|---|
| Programming | Python |
| Data processing | pandas, NumPy |
| Data storage | Parquet, CSV |
| Machine learning | XGBoost |
| Evaluation | scikit-learn |
| Visualisation | Matplotlib, Seaborn |
| Backend | Node.js, Express |
| CSV processing | csv-parse |
| Frontend | HTML5, CSS3, JavaScript |
| Charts | Chart.js |
| Weather source | ERA5 / Copernicus CDS |
| Air-quality source | CPCB |

## Installation and Local Setup

### Prerequisites

| Requirement | Purpose |
|---|---|
| Node.js 18 or newer | Dashboard backend |
| npm | Dependency installation |
| Python 3 | Forecasting notebook |
| Jupyter Notebook | Running inference |
| Parquet dataset | Forecast input |
| 42 XGBoost model files | Forecast inference |

### 1. Clone the repository

```bash
git clone <YOUR_AEROCAST_REPOSITORY_URL>
cd AeroCast
```

### 2. Run the dashboard

Navigate to the backend directory:

```bash
cd AeroCast_Dashboard/backend
npm install
npm start
```

Open:

```text
http://localhost:3000
```

The backend reads the three forecast CSV files from:

```text
AeroCast_Dashboard/backend/evaluation/
```

All three files must be present for the complete dashboard to display its data.

### 3. Regenerate forecasts (optional)

The forecasting notebook requires Python dependencies and the external dataset/model assets.

From the project root, install the required packages:

```bash
pip install pandas numpy pyarrow xgboost scikit-learn matplotlib seaborn jupyter
```

Start Jupyter Notebook:

```bash
cd notebooks
jupyter notebook
```

Open:

```text
AeroCast_Forecasting.ipynb
```

The notebook expects the following project-level directories:

```text
data/processed/
models/
evaluation/
```

After obtaining the required assets, use **Kernel → Restart & Run All**.

The notebook performs compatibility checks before inference and stops if required models or features are unavailable.

### 4. Update dashboard data

After generating new forecasts, copy the three output CSV files into the dashboard backend's evaluation directory:

```cmd
copy evaluation\aerocast_forecast_results.csv AeroCast_Dashboard\backend\evaluation\
copy evaluation\aerocast_aqi_forecast.csv AeroCast_Dashboard\backend\evaluation\
copy evaluation\aerocast_trend_analysis.csv AeroCast_Dashboard\backend\evaluation\
```

Restart or refresh the dashboard to view the updated snapshot.

## API Documentation

The Express backend exposes the exported forecast data through the following REST endpoints.

Base URL:

`http://localhost:3000`

| Endpoint | Method | Description |
|---|---|---|
| `/api/health` | GET | Backend and data-file availability |
| `/api/forecast` | GET | Forecast records |
| `/api/aqi` | GET | Indicative AQI results |
| `/api/trends` | GET | Pollutant trend analysis |
| `/api/summary` | GET | Aggregated dashboard summary |
| `/api/stations` | GET | Available monitoring stations |

### Example: Health Check

```bash
curl http://localhost:3000/api/health
```

### Example: Forecast Data

```bash
curl http://localhost:3000/api/forecast?station=site_124
```

### Example: AQI Data

```bash
curl http://localhost:3000/api/aqi
```

### Example: Trend Data

```bash
curl http://localhost:3000/api/trends
```

### API Design Notes

- All endpoints return JSON.
- The API reads the three expected CSV files.
- CSV data is re-read on each request.
- Missing or malformed files produce structured errors.
- The forecast endpoint supports station filtering.
- The backend serves the frontend as static content.

The API does not expose the Parquet dataset or pretrained model files.

## Project Structure

```text
AeroCast/
│
├── README.md
├── .gitignore
│
├── data/
│   └── processed/
│       └── PM25_MASTER_CPCB_ERA5_2021_2025.parquet
│
├── models/
│   └── 42 pretrained XGBoost JSON models
│
├── evaluation/
│   └── Notebook-generated outputs
│
├── images/
│   ├── aerocast-overview.png
│   ├── aerocast-forecast.png
│   ├── aerocast-aqi.png
│   ├── aerocast-pollutants.png
│   └── aerocast-trends.png
│
├── notebooks/
│   └── AeroCast_Forecasting.ipynb
│
└── AeroCast_Dashboard/
    │
    ├── backend/
    │   ├── package.json
    │   ├── package-lock.json
    │   ├── server.js
    │   └── evaluation/
    │       ├── aerocast_forecast_results.csv
    │       ├── aerocast_aqi_forecast.csv
    │       └── aerocast_trend_analysis.csv
    │
    └── frontend/
        ├── index.html
        ├── style.css
        ├── app.js
        └── assets/
            └── favicon.svg
```

The Parquet dataset and model files are local assets and are not committed to the repository. The dashboard uses the three committed CSV snapshots.

## Limitations and Future Scope

### Current Limitations

- Historical dataset coverage is limited to Delhi and 15 monitoring stations.
- The dataset ends on 31 December 2025.
- The current dashboard displays an exported forecast snapshot.
- Forecast generation is a manual notebook workflow.
- The system forecasts one station per notebook run.
- AQI values are indicative rather than official CPCB AQI.
- Model training provenance is external to this repository.
- No verified accuracy metrics are currently published.
- ERA5 reanalysis is not a future weather forecast.
- Independent horizon models may produce non-smooth forecast trajectories.
- The application is not a production-grade public-health monitoring service.

### Future Improvements

- Reproducible model training and evaluation pipeline.
- Chronological and rolling-origin validation.
- Per-pollutant and per-horizon error analysis.
- Forecast monitoring against subsequently observed values.
- Official-style AQI calculation using prescribed averaging windows.
- Automated data ingestion and forecast generation.
- Multi-station forecasting and station-specific analytical outputs.
- Model and dataset versioning.
- Automated notebook and API tests.
- Integration of a Python inference service with the existing dashboard backend.

## Skills Demonstrated

- Applied machine-learning model integration.
- XGBoost model inspection and inference.
- Environmental data analysis.
- Time-series feature engineering.
- Historical lag and rolling-statistic validation.
- Multi-pollutant forecasting workflows.
- AQI breakpoint calculations.
- Trend and dominant-pollutant analysis.
- Python data processing and CSV exports.
- REST API development using Node.js and Express.
- Responsive frontend development.
- Interactive dashboard development with Chart.js.
- End-to-end integration and technical documentation.

## Data Sources and References

**Central Pollution Control Board (CPCB)**  
Source of the historical air-quality observations used in the compiled dataset.

**ERA5 — Copernicus Climate Change Service**

Hersbach, H. et al. (2023). *ERA5 hourly data on single levels from 1940 to present.*

DOI: [10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47)

**Libraries and Frameworks**

- [XGBoost](https://xgboost.ai/)
- [pandas](https://pandas.pydata.org/)
- [NumPy](https://numpy.org/)
- [scikit-learn](https://scikit-learn.org/)
- [Express](https://expressjs.com/)
- [Chart.js](https://www.chartjs.org/)
- [csv-parse](https://csv.js.org/parse/)

## Author

**Rounak Ghosh**  
B.Tech — Information Technology  
Asansol Engineering College, West Bengal, India

GitHub: [rounakghosh345123](https://github.com/rounakghosh345123)

## Project Status

AeroCast currently provides a working forecasting-inference workflow, exported multi-pollutant forecast results, a CSV-backed REST API, and an interactive dashboard.

The deployed dashboard is available here:

**[Open AeroCast Live Dashboard](https://aerocast-l6mz.onrender.com/)**

The live dashboard presents the committed forecast snapshot. Generating new forecasts still requires the local Python notebook and the separately obtained dataset and pretrained model assets.

---

<p align="center">
  <strong>AeroCast</strong><br>
  Multi-Pollutant Forecasting. Data-Driven Insights. Cleaner Decisions.
</p>