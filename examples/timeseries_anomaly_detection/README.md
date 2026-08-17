# Time series anomaly detection (CSV + scikit-learn)

Load a time series from a CSV with pandas, build lag/rolling/calendar
features, and flag anomalies with scikit-learn.

## Install

```bash
pip install -r examples/timeseries_anomaly_detection/requirements.txt
```

Run commands from this directory so the local pandas source tree is not
imported in place of the installed package:

```bash
cd examples/timeseries_anomaly_detection
```

## Quick start

Score the built-in sample series (hourly sensor data with labeled spikes):

```bash
python detect.py --sample --output anomalies.csv --plot anomaly_plot.png
```

Score your own CSV:

```bash
python detect.py --csv data/sample_timeseries.csv \
  --timestamp-col timestamp \
  --value-cols value \
  --method isolation_forest \
  --contamination 0.02 \
  --output anomalies.csv
```

Compare every detector and majority-vote an ensemble:

```bash
python detect.py --csv data/sample_timeseries.csv --compare --output anomalies.csv
```

Write only flagged rows:

```bash
python detect.py --csv data/sample_timeseries.csv --anomalies-only --output flags.csv
```

The output CSV keeps the original columns and adds:

- `anomaly_score` — higher means more anomalous
- `is_anomaly` — boolean flag

If the input has a `true_anomaly` column, precision/recall/F1 are printed.
`--compare` adds per-method score/flag columns and a metrics table.

## Methods

| `--method` | Notes |
| --- | --- |
| `isolation_forest` | Default. Isolation Forest on scaled lag/rolling features. |
| `local_outlier_factor` | Density-based local outliers. |
| `one_class_svm` | RBF One-Class SVM (PCA-reduced features). |
| `elliptic_envelope` | Robust covariance / Mahalanobis outliers. |
| `zscore` | Causal rolling z-score baseline (no sklearn model). |
| `ensemble` | Majority vote across all of the methods above. |

Tune `--windows` and `--lags` to the sampling rate (for example
`--windows 7,14,30 --lags 1,7` for daily data).

## Python API

```python
from detect import compare_methods, detect_anomalies, generate_sample_timeseries

df = generate_sample_timeseries()
scored = detect_anomalies(df, method="isolation_forest", contamination=0.02)
print(scored.loc[scored["is_anomaly"], ["timestamp", "value", "anomaly_score"]])

all_methods, metrics = compare_methods(df, contamination=0.02)
print(metrics)
```

Column names are inferred when omitted: a datetime-like column is used as
the timestamp, and remaining numeric columns (except `true_anomaly`) are
scored.

## Tests

```bash
python -m pytest
```
