# CRISP-DM EDA & Modeling on Uber Bookings (Kaggle)

This repo contains our end‑to‑end **CRISP-DM** workflow on a ride‑sharing bookings dataset (~148k rows). It covers **EDA**, **data cleaning**, **outlier handling**, **clustering**, and **regression** (Ridge vs Gradient Boosting) with a **temporal holdout**.

**Medium article:** [EDA of Uber Bookings Dataset using ChatGPT-5](https://medium.com/@parthmaradia2002/crisp-dm-exploratory-data-analysis-eda-of-uber-bookings-dataset-with-chatgpt-5-c4f8a553b50e)

**PDF Link for Chat**: [ChatGPT-5 EDA PDF](https://drive.google.com/file/d/18zRFvZN5ox1-D7cBDLtVcnHbY_XYMR4V/view?usp=sharing)

**Kaggle Link for Dataset**: [Uber Data Analytics](https://www.kaggle.com/datasets/yashdevladdha/uber-ride-analytics-dashboard/data)

> **Note:** To regenerate all artifacts and plots, place the raw CSV at `data/ncr_ride_bookings.csv` and run `python scripts/compile_repo.py`.

## Highlights
- **Outliers:** IQR flags + p01–p99 winsorization for distance, VTAT, CTAT, value/km.
- **Features:** distance, hour/day/month (+ sin/cos), VTAT/CTAT, ratings (+missing flags), vehicle, payment, pickup/drop (Top‑K+Other).
- **Clustering:** MiniBatchKMeans (k≈4) for short‑haul, commuter, premium/airport, and edge regimes.
- **Modeling:** Baseline vs RidgeCV vs GradientBoosting; GBM typically wins on MAE/RMSE.

## Repo structure
```
.
├── data/
│   └── ncr_ride_bookings.csv          # place raw here to reproduce
├── artifacts/                         # CSV outputs (generated)
├── plots/                             # PNGs (generated)
└── scripts/
    ├── compile_repo.py                # end-to-end artifact generator
    └── train_minimal.py               # quick training script (GBM)
```

## How to run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Generate all artifacts and plots from raw
python scripts/compile_repo.py

# (Optional) Quick model-only run on processed data
python scripts/train_minimal.py
```

## Method (CRISP-DM)
1. Business understanding → explain/predict booking value; surface actionable levers.
2. Data understanding → distributions + Value vs Distance.
3. Preparation → dedupe, time parsing, numeric coercion, Top‑K+Other categoricals.
4. Feature engineering → time, distance, VTAT/CTAT, ratings, value/km.
5. Outliers → IQR flags + winsorized copies.
6. Clustering → k=4 diagnostic regimes.
7. Modeling → temporal holdout, MAE/RMSE/R², residuals & segment checks.

## Notes
- Keep “Customer ID” out by default for generalization; evaluate as a sensitivity.
- Consider Quantile GBM if you need P50/P90 fare ranges.
