# T20 Fantasy Impact Model

ML-driven T20 cricket fantasy team optimizer. Trains LightGBM models on historical ball-by-ball T20 data to predict batting runs and bowling impact, then builds an optimal Dream11-style XI under credit and role constraints.

## What it does

- **Part A — Offline Training**: Ingests T20 ball-by-ball CSVs, engineers career/form/usage features per player, and trains dual LightGBM models (mean + P90 quantile) for batting runs and bowling impact score.
- **Part B — Match Day Engine**: Loads trained artifacts, scores a given match squad (ML prediction + reliability/market/selection adjustments), and optimizes an 11-player team respecting role minimums (WK/BAT/BOWL/AR) and a 100-credit budget. Assigns Captain/Vice-Captain by upside-weighted scoring.

## Stack

- Python, pandas, numpy
- LightGBM (mean + quantile regression)
- joblib (model persistence), pyarrow/parquet (history storage)

## Structure

- `t20-model.ipynb` — full pipeline: training (Part A) and match-day team optimization (Part B)
- `cricket-betting.ipynb` — alternate training pipeline (XGBoost/LightGBM/BayesianRidge) for cricket player performance prediction
- `artifacts/` — generated models, player history, and global stats (produced by training)

## Usage

Run Part A on a directory of T20 ball-by-ball + `_info.csv` files to produce `artifacts/`. Run Part B with a `MATCH_SQUAD` list of available players to get a projected optimal XI with captain/vice-captain picks.

---

## Author

**Jeyadev R** · AI/ML Engineer & Full-Stack Developer · Chennai, India

- Portfolio: [jeyadev.dev](https://jeyadev.dev/projects/t20-fantasy-impact-model)
- GitHub: [@jeyadev-jd](https://github.com/jeyadev-jd)
- LinkedIn: [r-jeyadev](https://www.linkedin.com/in/r-jeyadev)

If this project is useful to you, a ⭐ on the repo helps others find it.
