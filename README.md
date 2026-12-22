# AeroCast --- Multi-Pollutant Air Quality Forecasting & Analysis

AeroCast is an applied machine-learning project that forecasts **seven
air pollutants at six horizons (+1 h to +72 h)** for a monitoring
station in Delhi, using historical CPCB (Central Pollution Control
Board) observations combined with ERA5 reanalysis weather features. A
Jupyter notebook runs **42 pretrained XGBoost regression models** and
exports forecast, AQI and trend tables as CSV files; a small
Node.js/Express API serves those files to a responsive
HTML/CSS/JavaScript dashboard.

> **Read this first.** AeroCast produces *model-based estimates* derived
> from a historical dataset ending on 31 December 2025. They are not
> measurements, not guaranteed future values, and not a substitute for
> official air-quality bulletins. The dashboard displays **previously
> exported** results; it does not run the Python pipeline or retrain
> anything. The 42 models were **pretrained by another contributor**;
> this repository's own work is the inference/integration notebook, the
> AQI and trend analysis, the API and the dashboard.

## Table of Contents

1.  [Overview](#1-overview)
2.  [Key Features](#2-key-features)
3.  [Dashboard Preview](#3-dashboard-preview)
4.  [System Architecture](#4-system-architecture)
5.  [Technology Stack](#5-technology-stack)
6.  [Dataset and Features](#6-dataset-and-features)
7.  [Machine Learning Methodology](#7-machine-learning-methodology)
8.  [Evaluation and Performance](#8-evaluation-and-performance)
9.  [Forecast Output Files](#9-forecast-output-files)
10. [Indicative AQI Calculation and
    Limitations](#10-indicative-aqi-calculation-and-limitations)
11. [Local Installation and Setup
    (Windows)](#11-local-installation-and-setup-windows)
12. [API Documentation](#12-api-documentation)
13. [Project Limitations](#13-project-limitations)
14. [Future Improvements](#14-future-improvements)
15. [Project Structure](#15-project-structure)
16. [Skills Demonstrated](#16-skills-demonstrated)
17. [Author, Credits and License](#17-author-credits-and-license)
18. [Project Status and Reproducibility
    Notes](#18-project-status-and-reproducibility-notes)

## 1. Overview

**The problem.** Air quality changes with emissions, weather and time of
day. Knowing only the current concentration of one pollutant is rarely
enough to anticipate how a day or a weekend will unfold. Different
pollutants also behave differently: particulate matter (PM2.5, PM10) is
strongly shaped by atmospheric mixing and wind, while ozone (O3) is
formed photochemically and follows a very different daily cycle.
Forecasting several pollutants at several lead times therefore gives a
fuller picture than a single number.

**What AeroCast does.**

-   Loads a processed Parquet dataset of hourly CPCB observations and
    ERA5-derived features.
-   Loads **42 pretrained XGBoost models** --- one per pollutant ×
    horizon (7 × 6) --- and checks that the dataset can supply exactly
    the features each model expects.
-   Generates 42 concentration forecasts from a chosen station and
    forecast origin, then derives an **indicative AQI**, the **dominant
    pollutant** at each horizon and a **trend** for each pollutant.
-   Exports the results as CSV and visualises them in a dashboard served
    by Node.js/Express.

**Pollutants:** PM2.5, PM10, NO2, SO2, CO, O3 (ozone), NH3.\
**Horizons:** +1 h, +6 h, +12 h, +24 h, +48 h, +72 h.

## 2. Key Features

Only features that exist in the current code are listed.

**Forecasting workflow (notebook)** - Seven pollutants × six horizons =
42 forecasts per run, from independent pretrained XGBoost regressors. -
Automatic model discovery from filenames, a model inventory (objective,
tree count, feature count, stored feature names) and a per-model
**feature compatibility check** that stops the run on any mismatch. -
Station and forecast-origin selection (`STATION_ID`, `FORECAST_TIME`). -
A check that the forecast-origin features contain no information from
after the origin. - Indicative CPCB-style AQI per horizon, dominant
pollutant per horizon, and a +1 h → +72 h trend per pollutant. -
Optional historical inference comparison (MAE, RMSE, R², persistence
baseline) --- see [Section 8](#8-evaluation-and-performance).

**Backend** - CSV-backed Node.js/Express REST API (`/api/health`,
`/api/forecast`, `/api/aqi`, `/api/trends`, `/api/summary`,
`/api/stations`). - CSV files are re-read on every request; clear JSON
errors for missing, malformed or mismatched files. - Only the
`frontend/` folder is served as static content.

**Dashboard (HTML, CSS, vanilla JavaScript, Chart.js)** - Six views:
Overview, Forecast, Pollutants, AQI Analysis, Trends, Models. - KPI
cards, a peak-AQI hero card with a per-horizon AQI strip, and AQI bars
coloured by category. - Interactive forecast line chart (latest
observation followed by the six forecast points) with pollutant toggles;
selecting several pollutants switches to an index view because the units
differ. - Seven pollutant cards, a sortable forecast table and a
per-pollutant detail dialog. - Trend table and percentage-change bar
chart; model inventory page (a tick means the model produced a forecast
in the latest export). - Station dropdown populated from the exported
results (a single station in the current export). - Responsive layout,
skeleton loading states, and explicit empty/error states (including
"AeroCast backend unavailable").

*Note on "historical" charts:* the dashboard chart shows the **latest
observation plus the forecasts**, not a multi-day observed history. The
notebook additionally saves static figures that include the preceding 72
hours of observations (`evaluation/figures/`).

## 3. Dashboard Preview

The screenshots below show the dashboard interface and are stored in the
repository's `images/` folder.

**Overview --- KPI cards and peak-AQI hero**

![AeroCast overview: forecast AQI, dominant pollutant, forecast horizon,
model count and per-horizon AQI strip](images/aerocast-overview.png)

**72-hour pollutant forecast** (PM2.5 shown; dashed segment connects the
latest observation to the first forecast)

![AeroCast 72-hour PM2.5 forecast line chart with pollutant
selector](images/aerocast-forecast.png)

**Indicative forecast AQI by horizon**

![AeroCast bar chart of indicative forecast AQI at +1h, +6h, +12h, +24h,
+48h and +72h](images/aerocast-aqi.png)

**Pollutant cards and forecast table**

![AeroCast pollutant cards and sortable forecast table for seven
pollutants](images/aerocast-pollutants.png)

**Trend analysis**

![AeroCast trend table and percentage-change bar chart for each
pollutant](images/aerocast-trends.png)

The screenshots show one exported run: station `site_124`, forecast
origin **31 Dec 2025, 23:00 UTC**.

## 4. System Architecture

``` mermaid
flowchart LR
    subgraph OFFLINE["Offline - Python / Jupyter (run manually)"]
        D[("Processed dataset<br/>PM25_MASTER_CPCB_ERA5_2021_2025.parquet")]
        M["42 pretrained XGBoost models<br/>(JSON files, read-only)"]
        N["AeroCast_Forecasting.ipynb<br/>features, compatibility check,<br/>inference, AQI, trends"]
        C[("evaluation/*.csv<br/>forecast, AQI, trends")]
        D --> N
        M --> N
        N --> C
    end
    subgraph SERVE["Serving - Node.js + Express"]
        B["server.js<br/>reads three CSV files"]
        A["REST API /api/*"]
        B --> A
    end
    subgraph UI["Browser"]
        F["HTML + CSS + JavaScript + Chart.js<br/>KPIs, charts, tables, indicators"]
    end
    C -- "copied to backend/evaluation/" --> B
    A -- "JSON over HTTP" --> F
```

1.  **Historical processed dataset** (Parquet) --- hourly CPCB
    observations plus ERA5-derived features.
2.  **Pretrained XGBoost models** --- 42 JSON files, loaded read-only.
3.  **Python notebook** --- builds model inputs, verifies compatibility,
    runs inference, derives AQI/trends and exports CSV.
4.  **CSV outputs** in the project-level `evaluation/` folder.
5.  **Node.js/Express backend** --- reads the three dashboard CSV copies
    from `AeroCast_Dashboard/backend/evaluation/` and exposes them as
    JSON.
6.  **Frontend** --- requests the API and renders charts, tables,
    summaries and indicators.

**What the dashboard does *not* do:** it does not execute Python, does
not load the model JSON files, does not retrain or re-run inference, and
contains no machine-learning code. **Refresh Data** simply re-reads the
CSV files through the API.

## 5. Technology Stack

  ---------------------------------------------------------------------------------------------
  Role                    Technologies              Evidence
  ----------------------- ------------------------- -------------------------------------------
  Data processing and     Python, pandas, NumPy,    Notebook imports/usage; pandas needs a
  analysis                Parquet support           Parquet engine for `read_parquet`
                          (e.g. `pyarrow`)          

  Machine learning        XGBoost (`XGBRegressor`,  Notebook imports; scikit-learn is used for
                          JSON model files);        metrics in the optional comparison
                          scikit-learn              
                          (`mean_absolute_error`,   
                          `mean_squared_error`,     
                          `r2_score`)               

  Visualisation in the    matplotlib, seaborn       Notebook imports
  notebook                                          

  Backend                 Node.js (≥ 18), Express   `AeroCast_Dashboard/backend/package.json`
                          `^4.21.2`, csv-parse      
                          `^5.6.0`                  

  Frontend                HTML5, CSS3, vanilla      `frontend/index.html`
                          JavaScript, Chart.js      
                          `4.4.7` (jsDelivr CDN)    

  Data storage            Parquet (processed        Project layout
                          dataset), JSON (models),  
                          CSV (forecast outputs)    

  Original data           `cdsapi` (Copernicus      Used in upstream data preparation, not
  acquisition (upstream)  Climate Data Store        needed to run AeroCast
                          client)                   
  ---------------------------------------------------------------------------------------------

The dashboard needs internet access once per page load to fetch Chart.js
from the CDN.

## 6. Dataset and Features

### Dataset summary

  ----------------------------------------------------------------------------------------------------------
  Item                    Value                                                      Notes
  ----------------------- ---------------------------------------------------------- -----------------------
  Processed file          `data/processed/PM25_MASTER_CPCB_ERA5_2021_2025.parquet`   Local project asset;
                                                                                     not committed to GitHub

  Period                  2021--2025, hourly, timestamps handled as UTC              The notebook reports
                                                                                     the exact range when
                                                                                     run

  Region / stations       Delhi; 15 stations; 657,360 rows                           Dataset dimensions
                                                                                     recorded in the
                                                                                     upstream workflow

  Observation source      CPCB hourly air-quality observations, compiled upstream as Original download URL
                          `MASTER_CPCB_DELHI_2021_2025.csv`                          and compiled dataset
                                                                                     redistribution terms
                                                                                     are not recorded in
                                                                                     this repository

  Weather source          ERA5 reanalysis, single levels, via the Copernicus Climate Recorded in upstream
                          Data Store (CDS) API; hourly; Delhi-area bounding box      extraction code
                          28.45--28.90 °N, 76.95--77.40 °E                           

  ERA5 variables          Boundary-layer height, 2 m temperature, 2 m dew-point      Recorded in upstream
  requested               temperature, 10 m u-wind, 10 m v-wind                      extraction code

  Station-to-ERA5         Not fully documented in the supplied project files         Exact matching,
  matching and cleaning                                                              missing-value and
                                                                                     cleaning rules are not
                                                                                     specified here
  ----------------------------------------------------------------------------------------------------------

### Columns the project relies on

-   Identifiers: `Timestamp`, `Station ID`, `Station Name`.
-   Target pollutants: `PM2.5 (µg/m³)`, `PM10 (µg/m³)`, `NO2 (µg/m³)`,
    `SO2 (µg/m³)`, `CO (mg/m³)`, `Ozone (µg/m³)`, `NH3 (µg/m³)`.
-   CPCB meteorology columns referenced upstream: air temperature (AT),
    relative humidity (RH), wind speed (WS), rainfall (RF), solar
    radiation (SR), barometric pressure (BP).

### Model input features

The model inputs are the dataset's numeric columns, excluding
identifiers, AQI columns and target columns, as defined in the upstream
training script. The feature families found in upstream feature
engineering include:

-   Current CPCB pollutant and meteorological observations.
-   ERA5 base variables and derived quantities (wind speed and
    direction, temperatures in °C, dew-point spread).
-   ERA5 lag features at 1, 3, 6, 12 and 24 h and rolling mean /
    standard-deviation features over 3, 6, 12 and 24 h, plus ERA5 change
    features --- computed station-wise from past values only.
-   Pollutant × meteorology interaction features (e.g. PM2.5 ×
    boundary-layer height).
-   Calendar features (hour, month, day of year, with cyclical
    encodings).

The exact feature count is not stated here because the notebook reads
each model's feature names from its JSON file and verifies them against
the dataset at run time. Every model is checked individually before
inference.

### Data and model availability

The Parquet dataset and the 42 model files are excluded from this GitHub
repository. They are not currently published as release assets or Git
LFS objects. To rerun the notebook, obtain the dataset and model files
from their respective providers and place them at the paths shown in
[Section 15](#15-project-structure). Redistribution rights must be
confirmed with the original data and model providers.

### Data limitations

-   Coverage is a single city, 15 stations and five years; results may
    not transfer to other cities or to future years with different
    emission or weather regimes.
-   Sensor observations contain gaps and outliers; the handling of
    missing values upstream is not documented here.
-   ERA5 is a gridded reanalysis, not an on-site measurement, so
    station-level weather is approximate.

## 7. Machine Learning Methodology

### Model setup

-   **One model per (pollutant, horizon)** → 7 × 6 = **42 independent
    XGBoost regressors** (`reg:squarederror`).
-   **Target:** the pollutant concentration at *t + h* hours for the
    same station (h ∈ {1, 6, 12, 24, 48, 72}).
-   **Input:** the feature vector at the forecast origin *t*. All 42
    models receive the same origin feature vector and their outputs are
    independent; no forecast is fed into another model.
-   Negative predictions are clipped to 0 (concentrations cannot be
    negative).

### What this repository's notebook does (`notebooks/AeroCast_Forecasting.ipynb`)

  -----------------------------------------------------------------------
  Section                             Purpose
  ----------------------------------- -----------------------------------
  3--5                                Load the Parquet file, validate it
                                      (duplicates, hourly continuity),
                                      choose station and forecast origin

  6                                   Define the expected input table and
                                      re-compute sample engineered
                                      columns (lags, rolling statistics,
                                      calendar, interactions) to confirm
                                      they are station-wise and past-only

  7                                   Scan `models/` recursively, map
                                      filenames to `POLLUTANT_<h>h`, and
                                      read each model's objective, tree
                                      count, feature count and stored
                                      feature names. Stops if fewer than
                                      42 models are found

  8                                   Compatibility table (PASS/FAIL per
                                      model). Stops on any FAIL --- no
                                      predictions are made for
                                      incompatible models

  9--11                               Load models read-only
                                      (`load_model`, no `fit`), run the
                                      no-future-data guard, generate and
                                      tabulate 42 forecasts

  12--17                              Charts, AQI, dominant pollutant,
                                      trends, summary

  18                                  Export the three CSV files and
                                      check that the model files were not
                                      modified

  Appendix A                          Optional historical inference
                                      comparison (see Section 8)
  -----------------------------------------------------------------------

The notebook never retrains, fine-tunes or overwrites a model. `models/`
is treated as read-only.

### Training provenance

The 42 models were produced upstream by another contributor; the
contributor's identity and source commit are not recorded in this
repository. The reference training script (not part of the AeroCast
notebook) shows:

-   A chronological split: 2021--2023 training, 2024 validation, 2025
    test.
-   XGBoost settings of 800 trees, learning rate 0.05, max depth 8,
    subsample 0.8, column subsample 0.8, `hist` tree method, seed 42.

These settings are taken from the reference script's source. The JSON
model files themselves do not record a training period, so it cannot be
proven from the files alone that the supplied models were produced by
exactly that script. The AeroCast notebook demonstrates **model
integration and inference**; it does **not** document or reproduce the
original training run.

## 8. Evaluation and Performance

**No verified model-performance metrics are published in this
repository.**

The reference training script defines a validation year (2024) and a
test year (2025), but the supplied project files do not include stored
MAE, RMSE or R² results. The forecast CSVs contain predictions, not
ground-truth comparisons, so they cannot establish accuracy.

### Historical inference comparison available in the notebook

The notebook includes an optional historical inference comparison that
can calculate MAE, RMSE and R² for all 42 models and compare them with a
persistence baseline (the future value equals the current value).

-   Evaluation origins: every 6th hour, all stations, from
    `HELD_OUT_START = "2025-01-01"` (UTC).
-   Actual value: the same station's measurement at *t + h*.
-   Output: `evaluation/aerocast_historical_inference_comparison.csv`.
-   The output includes `model`, `pollutant`, `horizon`, `n_eval`,
    `MAE`, `RMSE`, `R2`, `persistence_MAE` and
    `MAE_gain_vs_persistence_%`.

Because the supplied model files do not record their training period,
this should be described as a **historical inference comparison**, not a
certified held-out test. It represents a valid held-out evaluation only
if the models were trained exclusively on data before 2025.

Metric definitions: **MAE** is mean absolute error, **RMSE** is root
mean squared error, and **R²** is the coefficient of determination. MAE
and RMSE retain each pollutant's concentration unit and therefore should
not be compared directly across pollutants.

No claim is made that XGBoost outperforms another algorithm; this
repository does not contain a verified comparative benchmark.

## 9. Forecast Output Files

The notebook writes the three files into the project-level `evaluation/`
folder. For the dashboard, these files are copied into
`AeroCast_Dashboard/backend/evaluation/`. Timestamps are UTC. Station
identifiers are `Station ID` values from the dataset (e.g. `site_124`).

  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------
  File                              Content                 Columns
  --------------------------------- ----------------------- ----------------------------------------------------------------------------------------------------------------
  `aerocast_forecast_results.csv`   42 rows: one forecast   `Station_ID, Station_Name, Pollutant, Horizon, Forecast_Origin, Forecast_Time, Predicted_Concentration, Unit`
                                    per pollutant × horizon 

  `aerocast_aqi_forecast.csv`       6 rows: indicative AQI  `Horizon, Forecast_Time, AQI, Category, Dominant_Pollutant, Basis`
                                    per horizon             

  `aerocast_trend_analysis.csv`     7 rows: one per         `Pollutant, Unit, Current, +1h, +72h, Change, Change_Percentage, Trend, Change_vs_Current_%, Trend_vs_Current`
                                    pollutant               
  --------------------------------------------------------------------------------------------------------------------------------------------------------------------------

-   `Pollutant` uses the display names
    `PM2.5, PM10, NO2, SO2, CO, O3, NH3`. `Horizon` is hours (forecast
    file) or a label such as `+24h` (AQI file).
-   `Unit` is `µg/m³` for all pollutants except CO (`mg/m³`).
-   `Current` is the latest observation at the forecast origin; it is
    empty when that observation is missing, and the dashboard then shows
    **N/A**.
-   `Trend` compares the +1 h and +72 h forecasts: *Increasing*,
    *Decreasing* or *Approximately stable* (within ±5 %, configurable as
    `TREND_TOLERANCE_PCT`).

**How the dashboard uses them.** The Express backend reads the CSV files
on each API request and returns JSON ([Section
12](#12-api-documentation)). The frontend calls the API on load and on
**Refresh Data**, then renders KPIs, charts, tables and the model
inventory. **Refresh Data does not re-run the notebook or any model**
--- to see new forecasts, re-run the notebook, copy the updated CSVs
into the backend's `evaluation/` folder, then refresh the dashboard.

The notebook also saves static figures to `evaluation/figures/`.

## 10. Indicative AQI Calculation and Limitations

**The AQI shown in AeroCast is indicative, not an official CPCB AQI.**
It must not be used for regulatory purposes, compliance reporting or
public-health decisions.

### Concentration versus index

A pollutant forecast is a **concentration** (µg/m³; CO in mg/m³). An AQI
is a dimensionless **index (0--500)** obtained by mapping each
pollutant's concentration to a *sub-index* using breakpoint tables; the
AQI is the **highest sub-index**, and the pollutant producing it is the
**dominant pollutant**.

### What the code implements

For each pollutant, with the breakpoint band `[BP_lo, BP_hi]` containing
concentration `C` and index range `[I_lo, I_hi]`:

``` text
sub-index = (I_hi − I_lo) / (BP_hi − BP_lo) × (C − BP_lo) + I_lo
AQI       = max(sub-index over pollutants)
```

Breakpoints used (concentration bands per CPCB category; transcribed in
the notebook, Section 13):

  --------------------------------------------------------------------------------------------
  Pollutant   CPCB        Good     Satisfactory   Moderate   Poor        Very Poor    Severe
  (unit)      averaging                                                               
              period                                                                  
  ----------- ----------- -------- -------------- ---------- ----------- ------------ --------
  PM2.5       24 h        0--30    31--60         61--90     91--120     121--250     251+
  (µg/m³)     average                                                                 

  PM10        24 h        0--50    51--100        101--250   251--350    351--430     431+
  (µg/m³)     average                                                                 

  NO2 (µg/m³) 24 h        0--40    41--80         81--180    181--280    281--400     401+
              average                                                                 

  SO2 (µg/m³) 24 h        0--40    41--80         81--380    381--800    801--1600    1601+
              average                                                                 

  CO (mg/m³)  8 h max     0--1.0   1.1--2.0       2.1--10    10.1--17    17.1--34     34.1+
              moving                                                                  
              average                                                                 

  O3 (µg/m³)  8 h max     0--50    51--100        101--168   169--208    209--748     749+
              moving                                                                  
              average                                                                 

  NH3 (µg/m³) 24 h        0--200   201--400       401--800   801--1200   1201--1800   1801+
              average                                                                 
  --------------------------------------------------------------------------------------------

Category index ranges: Good 0--50, Satisfactory 51--100, Moderately
Polluted 101--200, Poor 201--300, Very Poor 301--400, Severe 401--500.

Additional rules in the implementation:

-   An AQI is produced only if **at least 3 pollutants** have a
    sub-index and **one of them is PM2.5 or PM10**; otherwise it is
    reported as *Insufficient data*.
-   A concentration falling in the small gap between two bands
    (e.g. 30--31 µg/m³) takes the lower edge of the next band.
-   CPCB leaves the top (*Severe*) band open-ended. **AeroCast's own
    assumption:** the open band is scaled with the width of the band
    below it and the sub-index is **capped at 500**.
-   The dashboard's headline AQI is the **peak across the six
    horizons**; every horizon is also shown.

**Worked example** (from the run shown in the screenshots): a PM2.5
forecast of 301.5 µg/m³ falls in the open "Severe" band, giving 401 + 99
× (301.5 − 251) / 129 ≈ **440**; 259.3 µg/m³ gives ≈ **407**.

### Why it is only indicative

-   **Averaging periods.** Official CPCB AQI uses 24-hour averages
    (PM2.5, PM10, NO2, SO2, NH3) and 8-hour maximum moving averages (CO,
    O3). The models forecast the concentration at **one specific hour**,
    and six sparse horizons cannot be converted into 24 h or 8 h
    averages without inventing values. An hourly concentration is
    therefore **not** equivalent to the official averaged input.
-   **Open-ended top band.** Values above \~400 depend on the
    extrapolation assumption described above and are not comparable with
    official bulletins.
-   **No regulatory validation.** Nothing here has been validated
    against official AQI publications.

The notebook and the dashboard label the AQI as *indicative* and record
this in the `Basis` column of `aerocast_aqi_forecast.csv`.

## 11. Local Installation and Setup (Windows)

### Prerequisites

  -----------------------------------------------------------------------------------------------------
  Needed for                          Requirement
  ----------------------------------- -----------------------------------------------------------------
  Dashboard only                      [Node.js](https://nodejs.org) LTS (v18 or newer, includes npm),
                                      the three CSV files in `AeroCast_Dashboard/backend/evaluation/`,
                                      internet access (Chart.js CDN)

  Regenerating forecasts (optional)   Python 3 (e.g. via Anaconda), Jupyter,
                                      `pandas numpy pyarrow xgboost scikit-learn matplotlib seaborn`,
                                      the Parquet dataset in `data/processed/` and the 42 model files
                                      in `models/`
  -----------------------------------------------------------------------------------------------------

No pinned `requirements.txt` is currently included. The package versions
used to save the pretrained XGBoost models are not documented here; use
a compatible XGBoost version when loading the model files.

### A. Run the dashboard locally

Replace `C:\path\to\AeroCast` with the folder where you cloned or copied
the project.

``` cmd
cd /d "C:\path\to\AeroCast\AeroCast_Dashboard\backend"
npm install
npm start
```

Open **http://localhost:3000** in your browser.

The backend reads the three dashboard CSVs from
`AeroCast_Dashboard/backend/evaluation/`. When the server starts, its
`Evaluation :` line should point to that folder, and all three required
files should show `[found]`.

### B. Deploy the dashboard on Render

The backend is a Node.js web service. To deploy the committed dashboard
snapshot on [Render](https://render.com/), create a **Web Service**
connected to this GitHub repository and use:

  Render setting   Value
  ---------------- ------------------------------
  Runtime          Node
  Branch           `main`
  Root Directory   `AeroCast_Dashboard/backend`
  Build Command    `npm install`
  Start Command    `npm start`

The service reads the three CSV files committed under
`AeroCast_Dashboard/backend/evaluation/`. The dashboard does not run the
Python notebook or load the XGBoost models in the hosted environment. A
free instance may spin down when idle, depending on Render's current
free-tier policy. The public service URL should be added here only after
the deployment has been tested successfully.

### C. Regenerate the forecasts (optional)

1.  Open **Anaconda Prompt**, install the dependencies, and start
    Jupyter from the `notebooks` folder:

    ``` cmd
    cd /d "C:\path\to\AeroCast\notebooks"
    pip install pandas numpy pyarrow xgboost scikit-learn matplotlib seaborn jupyter
    jupyter notebook
    ```

2.  Open `AeroCast_Forecasting.ipynb`. The notebook expects
    `../data/processed/`, `../models/` and `../evaluation/` relative to
    its own folder.

3.  In Section 5 optionally set `STATION_ID` and `FORECAST_TIME` (both
    default to `None`: first valid station, latest valid hour).

4.  Choose **Kernel → Restart & Run All**. The run stops with an
    explanatory error if models are missing or incompatible.

5.  Section 18 overwrites the three CSV files in the project-level
    `evaluation/` folder. Copy those three files into
    `AeroCast_Dashboard/backend/evaluation/`, then click **Refresh
    Data** in the dashboard.

Copy commands from the project root:

``` cmd
copy evaluation\aerocast_forecast_results.csv AeroCast_Dashboard\backend\evaluation\
copy evaluation\aerocast_aqi_forecast.csv AeroCast_Dashboard\backend\evaluation\
copy evaluation\aerocast_trend_analysis.csv AeroCast_Dashboard\backend\evaluation\
```

To use another port (default is `3000`, read from the `PORT` environment
variable):

``` cmd
set PORT=3001 && npm start
```

(PowerShell: `$env:PORT=3001; npm start`)

### Troubleshooting

  ----------------------------------------------------------------------------------------------
  Problem                             What to do
  ----------------------------------- ----------------------------------------------------------
  `'node' is not recognized` /        Install Node.js LTS, then close and reopen the terminal;
  `'npm' is not recognized`           check with `node -v` and `npm -v`.

  `npm install` fails or              Run `npm install` inside `AeroCast_Dashboard\backend` (the
  `Cannot find module 'express'`      folder that contains `package.json`).

  Dashboard shows "AeroCast backend   The server is not running. Start it with `npm start` and
  unavailable"                        keep that terminal open.

  Dashboard loads but shows a "Data   A CSV is absent from the folder printed on the
  file missing" notice                `Evaluation :` line. Run the notebook or copy the files
                                      there.

  Console shows `[MISSING]` for all   Check that the three CSVs are in
  CSVs although they exist            `AeroCast_Dashboard\backend\evaluation\` and that
                                      `EVALUATION_DIR` in `server.js` points to that folder.

  `Port 3000 is already in use`       Use another port (`set PORT=3001 && npm start`), or find
  (`EADDRINUSE`)                      and stop the process: `netstat -ano \| findstr :3000` then
                                      `taskkill /PID <pid> /F`.

  Charts say "Chart.js could not be   Check internet access; the library is loaded from
  loaded"                             `cdn.jsdelivr.net`.

  Notebook stops at Section 7 or 8    Fewer than 42 model files were found, or a model's
                                      expected features are not producible from the dataset.
                                      Read the printed table/message; do not retrain to "fix"
                                      it.

  Notebook cannot find the Parquet    Check
  file                                `data/processed/PM25_MASTER_CPCB_ERA5_2021_2025.parquet`
                                      and that the notebook is inside `notebooks/`.
  ----------------------------------------------------------------------------------------------

## 12. API Documentation

All endpoints use **GET** and return JSON. Responses are sent with
`Cache-Control: no-store`. There are **no query parameters except
`station` on `/api/forecast`**. Base URL locally:
`http://localhost:3000`.

Example values below are rounded and taken from the run shown in the
screenshots; the exact decimals in your CSV will differ.

### `GET /api/health`

Service check, plus whether each expected CSV exists.

``` json
{
  "status": "ok",
  "project": "AeroCast",
  "backend": "Node.js + Express",
  "data_files": {
    "aerocast_forecast_results.csv": true,
    "aerocast_aqi_forecast.csv": true,
    "aerocast_trend_analysis.csv": true
  }
}
```

### `GET /api/forecast`

The rows of `aerocast_forecast_results.csv` as an array. Numeric columns
are numbers; timestamps are ISO 8601 UTC. Optional
`?station=<Station_ID>` filters to one station (HTTP 404
`unknown_station` if the ID does not exist).

``` json
[
  {
    "Station_ID": "site_124",
    "Station_Name": "site_124",
    "Pollutant": "PM2.5",
    "Horizon": 1,
    "Forecast_Origin": "2025-12-31T23:00:00.000Z",
    "Forecast_Time": "2026-01-01T00:00:00.000Z",
    "Predicted_Concentration": 259.3,
    "Unit": "µg/m³"
  }
]
```

``` cmd
curl http://localhost:3000/api/forecast?station=site_124
```

### `GET /api/aqi`

The rows of `aerocast_aqi_forecast.csv`. The server adds `Horizon_h`
(the horizon as a number).

``` json
[
  {
    "Horizon": "+24h",
    "Forecast_Time": "2026-01-01T23:00:00.000Z",
    "AQI": 440,
    "Category": "Severe",
    "Dominant_Pollutant": "PM2.5",
    "Basis": "indicative: CPCB breakpoints applied to the forecast hourly concentration",
    "Horizon_h": 24
  }
]
```

### `GET /api/trends`

The rows of `aerocast_trend_analysis.csv`. Empty cells (for example a
missing `Current`) become `null`.

``` json
[
  {
    "Pollutant": "PM2.5",
    "Unit": "µg/m³",
    "Current": 299.0,
    "+1h": 259.3,
    "+72h": 250.3,
    "Change": -9.0,
    "Change_Percentage": -3.5,
    "Trend": "Approximately stable"
  }
]
```

Additional columns `Change_vs_Current_%` and `Trend_vs_Current` are also
returned.

### `GET /api/summary`

A compact dashboard summary derived from all three CSVs. Parts whose
file is missing are `null`, and the missing files are listed.

  --------------------------------------------------------------------------------------------------------------------------------------------------------
  Field                               Meaning
  ----------------------------------- --------------------------------------------------------------------------------------------------------------------
  `station`                           `{ id, name }` of the first station in the forecast file

  `forecast_origin`, `generated_at`   forecast origin timestamp; modification time of the forecast CSV

  `current_values`                    `{ "<Pollutant>": { value, unit } }` from the trend file

  `forecast_aqi`                      `{ peak: { horizon, horizon_hours, forecast_time, aqi, category, dominant_pollutant }, by_horizon: [...], basis }`

  `dominant_pollutant`                `{ at_peak, most_frequent, counts }`

  `overall_trend`                     `{ pollutant: "PM2.5", trend, change_percentage, counts }`

  `models`                            `{ pollutants, horizons, forecasts_available, expected: 42, complete }`

  `sources`, `missing_files`,         file names, row counts and modification times; problems found
  `errors`                            
  --------------------------------------------------------------------------------------------------------------------------------------------------------

### `GET /api/stations`

Unique stations found in the forecast file.

``` json
[ { "id": "site_124", "name": "site_124" } ]
```

### Errors

``` json
{
  "error": "missing_file",
  "message": "aerocast_aqi_forecast.csv was not found in the evaluation folder. Run the AeroCast notebook to export it.",
  "file": "aerocast_aqi_forecast.csv"
}
```

  -----------------------------------------------------------------------
  HTTP                    `error`                 Cause
  ----------------------- ----------------------- -----------------------
  404                     `missing_file`          Expected CSV absent

  404                     `unknown_station`       `?station=` value not
                                                  in the forecast file

  404                     `not_found`             Unknown `/api/*` path

  500                     `parse_error`,          Malformed CSV, missing
                          `schema_mismatch`,      columns, or unreadable
                          `read_error`            file
  -----------------------------------------------------------------------

The API reads exactly three hard-coded filenames; no request parameter
is used to build a file path.

## 13. Project Limitations

-   **Historical data and a fixed forecast origin.** The dataset ends on
    31 Dec 2025. The exported forecast shown in the screenshots starts
    from 31 Dec 2025, 23:00 UTC (the last hour of data), so there are no
    later observations against which that forecast can be compared.
-   **Not a live service.** There is no data ingestion, scheduling or
    automatic forecast regeneration. The dashboard shows exported CSVs;
    **Refresh Data** only re-reads them and never runs Python or the
    models.
-   **One station per export.** The notebook forecasts one station per
    run; the current export contains one station even though the dataset
    has 15. If several stations were exported, the AQI and trend files
    would still describe only the latest notebook run.
-   **Indicative AQI only** --- see [Section
    10](#10-indicative-aqi-calculation-and-limitations).
-   **Independent per-horizon models.** Each horizon is a separate model
    with no consistency constraint, so a forecast trajectory can be
    non-monotonic or jumpy. Interpret individual points with caution;
    this has not been analysed as a model error.
-   **No verified accuracy figures** are published yet ([Section
    8](#8-evaluation-and-performance)).
-   **Training provenance is external.** The models were trained
    upstream; the training run is not reproduced or documented by the
    notebook, and the JSON files do not record their training period.
-   **Single city, five years of history**; behaviour outside that
    regime is unknown.
-   **Weather is reanalysis, not forecast.** The forecast uses weather
    features at the forecast origin (and their past values); it does not
    use forecast weather for the target hours.
-   **Local-use dashboard.** No authentication, tests or deployment
    configuration are included in the application code; the dashboard is
    not presented as a production service.

## 14. Future Improvements

*These are ideas, not existing features.*

-   A reproducible training and evaluation pipeline with a documented
    chronological split and stored metrics.
-   Rolling-origin (walk-forward) time-series validation and per-horizon
    error analysis.
-   Forecast monitoring and error tracking against subsequently observed
    values.
-   Official-style AQI calculation using the prescribed 24 h / 8 h
    averaging windows.
-   Automated forecast regeneration (for example a scheduled job or a
    small Python inference service behind the existing `dataProvider`
    layer in `server.js`).
-   Live or scheduled data ingestion.
-   Multi-station export and per-station AQI/trend files.
-   Automated tests (backend API, notebook smoke test) and continuous
    integration.
-   Data and model versioning (for example DVC or Git LFS) and a
    `requirements.txt`/environment file.

## 15. Project Structure

``` text
AeroCast/
├── README.md
├── .gitignore
├── data/
│   └── processed/
│       └── PM25_MASTER_CPCB_ERA5_2021_2025.parquet   # local asset; not committed
├── models/                                           # 42 pretrained XGBoost JSON files; not committed
├── evaluation/                                       # notebook-generated outputs; ignored by Git
├── images/                                           # README dashboard screenshots
│   ├── aerocast-overview.png
│   ├── aerocast-forecast.png
│   ├── aerocast-aqi.png
│   ├── aerocast-pollutants.png
│   └── aerocast-trends.png
├── notebooks/
│   └── AeroCast_Forecasting.ipynb
└── AeroCast_Dashboard/
    ├── backend/
    │   ├── package.json
    │   ├── package-lock.json
    │   ├── server.js
    │   └── evaluation/
    │       ├── aerocast_forecast_results.csv
    │       ├── aerocast_aqi_forecast.csv
    │       └── aerocast_trend_analysis.csv
    └── frontend/
        ├── index.html
        ├── style.css
        ├── app.js
        └── assets/
            └── favicon.svg
```

The Express server serves only `AeroCast_Dashboard/frontend/` as static
content. The three CSV files are read by the backend from
`AeroCast_Dashboard/backend/evaluation/`; the processed dataset, model
files and notebook are not exposed over HTTP.

## 16. Skills Demonstrated

**Personal implementation work in this repository**

-   *Applied ML integration:* discovering and inspecting 42 pretrained
    models, verifying feature compatibility per model, running read-only
    inference, and guarding against future-data leakage.
-   *Time-series feature handling:* station-wise lag/rolling/calendar
    recipes and checks that they use past information only.
-   *Environmental data analysis:* multi-pollutant forecasts,
    dominant-pollutant logic, trend classification, CPCB-style
    breakpoint AQI with explicit documentation of its limits.
-   *Forecast output processing:* structured CSV exports with a stable
    schema.
-   *API development:* Express REST API with schema validation, error
    responses and path-safe file access.
-   *Frontend visualisation:* a responsive vanilla-JavaScript dashboard
    with Chart.js, loading/empty/error states and accessible
    interactions.
-   *Backend/frontend integration and documentation.*

**Inherited from other contributors (not claimed as personal work)**

-   The 42 pretrained XGBoost models and the training that produced
    them.
-   The upstream CPCB + ERA5 data-preparation workflow that produced the
    processed Parquet dataset; its preparer's identity is not recorded
    in the supplied project files.

## 17. Author, Credits and License

### Author

**Rounak Ghosh** --- B.Tech, Information Technology, Asansol Engineering
College\
GitHub: [rounakghosh345123](https://github.com/rounakghosh345123)

### Credits

-   **Central Pollution Control Board (CPCB), India** --- source of the
    air-quality observations used in the compiled dataset. The original
    download URL and the compiled dataset's redistribution terms were
    not supplied with this project.
-   **ERA5 reanalysis** --- Copernicus Climate Change Service (C3S) /
    ECMWF, accessed through the Climate Data Store. Reference:
    Hersbach, H. et al. (2023), *ERA5 hourly data on single levels from
    1940 to present*, C3S CDS, DOI:
    [10.24381/cds.adbb2d47](https://doi.org/10.24381/cds.adbb2d47).
-   **Pretrained XGBoost models** --- supplied by an external
    contributor. The contributor's name, profile and training commit
    were not included in the project materials, so no identity is
    attributed here.
-   **Upstream CPCB--ERA5 processed dataset** --- prepared before the
    AeroCast notebook workflow. The preparer's identity is not recorded
    in the supplied project files.
-   Open-source software: [XGBoost](https://xgboost.ai),
    [pandas](https://pandas.pydata.org), [NumPy](https://numpy.org),
    [scikit-learn](https://scikit-learn.org),
    [Express](https://expressjs.com),
    [csv-parse](https://csv.js.org/parse/), and
    [Chart.js](https://www.chartjs.org).

### License

No `LICENSE` file is included in this repository. Accordingly, the
source code is not currently offered under an open-source licence and
should be treated as **all rights reserved**. The dataset and pretrained
model files are separate third-party materials; their reuse and
redistribution are subject to the terms of their respective providers.

## 18. Project Status and Reproducibility Notes

-   The GitHub repository contains the notebook, dashboard source,
    screenshots and the three small CSV exports used by the dashboard.
-   The processed Parquet dataset and 42 pretrained XGBoost model files
    are not included in the repository. The notebook cannot be rerun
    from this repository alone without obtaining those assets
    separately.
-   The supplied CSVs are a saved forecast snapshot, not a live data
    feed. The displayed forecast origin is **31 December 2025, 23:00
    UTC**.
-   The model files' original training provenance and the compiled CPCB
    dataset's detailed source terms are not recorded in the supplied
    project materials.
-   No verified accuracy metrics or open-source licence are currently
    published.
-   The dashboard backend is configured to serve the committed CSV
    snapshot from `AeroCast_Dashboard/backend/evaluation/`. A public
    deployment URL is not listed here because a successful live
    deployment has not yet been confirmed.
