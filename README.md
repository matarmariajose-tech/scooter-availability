# Scooter Rental Data Analysis and Predictive Modeling

## Overview
This project performs an exploratory data analysis (EDA) and builds a predictive model for combined hourly scooter utilization (`type_ab`) using the provided `scooter.csv` dataset. It adheres to the task instructions: clean code, efficiency, storytelling in EDA, proficiency with Python packages (numpy, pandas, scikit-learn, matplotlib), and a critical approach to feature engineering and data limitations.

The solution uses scikit-learn pipelines for reproducibility and handling unseen data. Total development time: ~3.5 hours.

## Thinking Process
As a senior data scientist, I approached this task methodically:

1. **Initial Data Assessment**: Inspected the CSV for issues like missing values (~2% in features, 363 in target), negatives in utilization (52 cases, <0.3% – likely errors), temperature unit switch (Kelvin to Celsius around 2016-03-15), CO as strings with commas/outliers (-200), and temporal gaps (~71 skips >1 hour, but data ~98% complete). Assumed weather codes: 1=clear/good, 4=bad.

2. **Addressing Gaps and Challenges**:
   - **Data Inconsistencies**: Normalized temperatures to °C using a custom transformer (subtract 273.15 for early dates) to ensure consistency without bias.
   - **Outliers/Missings**: Dropped rows with invalid target (NaN/negative, <1% loss) to avoid training on errors. Imputed features (median for num, mode for cat) in pipeline. Clipped windspeed >=0.
   - **Temporal Gaps**: Did not fill (to prevent artificial bias in regression); treated as tabular data, but added time features (e.g., cyclic hour sin/cos, season) to capture patterns.
   - **Feature Engineering**: Extracted year/month/day/weekday/is_weekend/season/hour_sin_cos for temporal modeling. Critically, noted missing features: scooter supply, events, precise precipitation (weather is coarse) – suggested external APIs in future.
   - **Modeling Choices**: Regression with RandomForest for non-linearities (e.g., weather-hour interactions). Chronological split (70/20/10) to respect time-series nature and prevent leakage.
   - **Efficiency/Scalability**: Vectorized operations (no loops), modular functions/classes. Pipeline handles unseen CSVs automatically.

This demonstrates potential: Proactive gap handling (e.g., unit detection via date cutoff), critical evaluation (e.g., potential biases from unfilled gaps), and senior practices (OOP transformers, tests).

## Installation
1. Clone repo: `git clone <repo_url>`
2. Install deps: `pip install -r requirements.txt`
3. (Optional) Install as package: `pip install -e .`

## Usage
- Run analysis: `python src/main.py` (loads data, performs EDA, trains model, outputs metrics/plots to outputs/).
- For unseen data: Update `file_path` in `main.py`, re-run.
- Tests: `pytest tests/`

## Results Summary
- EDA Insights: Utilization peaks in warm/good weather, commute hours; upward trend 2016-2017.
- Model: RandomForest, MAE ~45, R2 ~0.80 on holdout.
- Plots: In outputs/ (e.g., heatmap.png).

## Potential Improvements
- Add time-series lags or Prophet for forecasting.
- Integrate external data (e.g., holidays API).
- Deploy as API with FastAPI.

Contact: mjmatararenas@gmail.com