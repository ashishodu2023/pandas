"""Time series anomaly detection from a CSV file using pandas and scikit-learn.

The detector builds lag, rolling, and calendar features so Isolation Forest,
Local Outlier Factor, and One-Class SVM see temporal context rather than
independent rows. A rolling z-score baseline is also available.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

import pandas as pd

METHODS = (
    "isolation_forest",
    "local_outlier_factor",
    "one_class_svm",
    "elliptic_envelope",
    "zscore",
    "ensemble",
)
COMPARABLE_METHODS = tuple(method for method in METHODS if method != "ensemble")
DEFAULT_WINDOWS = (3, 12, 24)
DEFAULT_LAGS = (1, 2, 3)
RESERVED_COLS = frozenset(
    {
        "true_anomaly",
        "is_anomaly",
        "anomaly_score",
        "label",
        "target",
    }
)
TIMESTAMP_ALIASES = ("timestamp", "datetime", "date", "time", "ds")


def generate_sample_timeseries(
    periods: int = 720,
    freq: str = "h",
    start: str = "2024-01-01",
    random_state: int = 42,
) -> pd.DataFrame:
    """Return hourly-like sensor data with labeled point and burst anomalies."""
    rng = np.random.default_rng(random_state)
    timestamps = pd.date_range(start=start, periods=periods, freq=freq)
    hour = timestamps.hour.to_numpy()
    weekday = timestamps.dayofweek.to_numpy()
    values = (
        50.0
        + 10.0 * np.sin(2.0 * np.pi * hour / 24.0)
        + 4.0 * np.sin(2.0 * np.pi * weekday / 7.0)
        + rng.normal(0.0, 1.5, size=periods)
    )
    true_anomaly = np.zeros(periods, dtype=bool)

    point_idx = np.unique(
        rng.choice(
            np.arange(48, periods - 48),
            size=max(periods // 90, 6),
            replace=False,
        )
    )
    for i in point_idx:
        values[i] += rng.choice([-1.0, 1.0]) * rng.uniform(28.0, 40.0)
        true_anomaly[i] = True

    burst_start = int(periods * 0.62)
    burst_len = 5
    values[burst_start : burst_start + burst_len] += 22.0
    true_anomaly[burst_start : burst_start + burst_len] = True

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "value": values,
            "true_anomaly": true_anomaly.astype(int),
        }
    )


def write_sample_csv(
    path: str | Path,
    *,
    periods: int = 720,
    freq: str = "h",
    start: str = "2024-01-01",
    random_state: int = 42,
) -> Path:
    """Write a labeled sample CSV and return the output path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    generate_sample_timeseries(
        periods=periods,
        freq=freq,
        start=start,
        random_state=random_state,
    ).to_csv(path, index=False)
    return path


def _infer_timestamp_col(df: pd.DataFrame, timestamp_col: str | None) -> str | None:
    if timestamp_col is not None:
        if timestamp_col not in df.columns:
            raise ValueError(
                f"Timestamp column {timestamp_col!r} not found. "
                f"Available columns: {list(df.columns)}"
            )
        return timestamp_col
    lowered = {str(col).lower(): col for col in df.columns}
    for alias in TIMESTAMP_ALIASES:
        if alias in lowered:
            return lowered[alias]
    for col in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[col]):
            return col
    for col in df.columns:
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().mean() >= 0.9:
            return col
    return None


def _infer_value_cols(
    df: pd.DataFrame,
    value_cols: str | list[str] | None,
    timestamp_col: str | None,
) -> list[str]:
    if value_cols is not None:
        cols = [value_cols] if isinstance(value_cols, str) else list(value_cols)
        missing = [col for col in cols if col not in df.columns]
        if missing:
            raise ValueError(f"Value column(s) not found: {missing}")
        return cols
    skip = RESERVED_COLS | ({timestamp_col} if timestamp_col else set())
    numeric = [
        col
        for col in df.columns
        if col not in skip and pd.api.types.is_numeric_dtype(df[col])
    ]
    if not numeric:
        raise ValueError("No numeric value columns found in the CSV.")
    return numeric


def load_timeseries(
    source: str | Path | pd.DataFrame,
    timestamp_col: str | None = None,
    value_cols: str | list[str] | None = None,
) -> tuple[pd.DataFrame, str | None, list[str]]:
    """Load a CSV or DataFrame and infer timestamp / value columns."""
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = pd.read_csv(source)

    ts_col = _infer_timestamp_col(df, timestamp_col)
    if ts_col is not None:
        df[ts_col] = pd.to_datetime(df[ts_col], errors="raise")
        df = df.sort_values(ts_col).reset_index(drop=True)
    values = _infer_value_cols(df, value_cols, ts_col)
    return df, ts_col, values


def make_features(
    df: pd.DataFrame,
    value_cols: list[str],
    timestamp_col: str | None = None,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    lags: tuple[int, ...] = DEFAULT_LAGS,
) -> pd.DataFrame:
    """Build lag, rolling, difference, and calendar features."""
    n = len(df)
    frames = [df[value_cols].astype(float)]
    valid_windows = tuple(w for w in windows if 1 < w < n)
    valid_lags = tuple(lag for lag in lags if 0 < lag < n)

    for col in value_cols:
        series = df[col].astype(float)
        frames.append(series.diff().rename(f"{col}_diff"))
        frames.extend(
            series.shift(lag).rename(f"{col}_lag_{lag}") for lag in valid_lags
        )
        for window in valid_windows:
            rolled = series.rolling(window, min_periods=1)
            frames.append(rolled.mean().rename(f"{col}_roll_mean_{window}"))
            frames.append(rolled.std().rename(f"{col}_roll_std_{window}"))
            frames.append((series - rolled.mean()).rename(f"{col}_roll_delta_{window}"))

    if timestamp_col is not None:
        ts = pd.to_datetime(df[timestamp_col])
        frames.append(
            pd.DataFrame(
                {
                    "hour": ts.dt.hour,
                    "dayofweek": ts.dt.dayofweek,
                    "month": ts.dt.month,
                    "is_weekend": (ts.dt.dayofweek >= 5).astype(int),
                },
                index=df.index,
            )
        )
        for col in value_cols:
            series = df[col].astype(float)
            hour_mean = series.groupby(ts.dt.hour).transform("mean")
            dow_mean = series.groupby(ts.dt.dayofweek).transform("mean")
            frames.append((series - hour_mean).rename(f"{col}_hour_resid"))
            frames.append((series - dow_mean).rename(f"{col}_dow_resid"))

    features = pd.concat(frames, axis=1)
    features = features.replace([np.inf, -np.inf], np.nan)
    features = features.fillna(features.median(numeric_only=True))
    features = features.fillna(0.0)
    return features


def _sklearn_scores(
    features: pd.DataFrame,
    method: str,
    contamination: float | str,
    random_state: int,
    n_neighbors: int,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        from sklearn.covariance import EllipticEnvelope
        from sklearn.decomposition import PCA
        from sklearn.ensemble import IsolationForest
        from sklearn.neighbors import LocalOutlierFactor
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import RobustScaler
        from sklearn.svm import OneClassSVM
    except ImportError as err:
        raise ImportError(
            "scikit-learn is required. Install it with: pip install scikit-learn"
        ) from err

    x = np.asarray(features, dtype=float)
    rate = 0.02 if contamination == "auto" else float(contamination)
    if method == "local_outlier_factor":
        neighbors = min(n_neighbors, max(len(x) - 1, 1))
        scaled = RobustScaler().fit_transform(x)
        model = LocalOutlierFactor(
            n_neighbors=neighbors,
            contamination=contamination,
        )
        labels = model.fit_predict(scaled)
        scores = -model.negative_outlier_factor_
        return labels, scores

    steps: list[tuple[str, object]] = [("scaler", RobustScaler())]
    n_components = min(10, x.shape[1], max(x.shape[0] - 1, 1))
    if method in {"one_class_svm", "elliptic_envelope"} and n_components >= 2:
        steps.append(("pca", PCA(n_components=n_components, random_state=random_state)))

    if method == "isolation_forest":
        estimator = IsolationForest(
            contamination=contamination,
            random_state=random_state,
            n_estimators=200,
        )
    elif method == "one_class_svm":
        estimator = OneClassSVM(
            kernel="rbf",
            gamma="scale",
            nu=min(max(rate, 0.001), 0.5),
        )
    elif method == "elliptic_envelope":
        estimator = EllipticEnvelope(
            contamination=min(max(rate, 0.001), 0.5),
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported sklearn method: {method!r}")

    steps.append(("model", estimator))
    pipeline = Pipeline(steps)
    labels = pipeline.fit_predict(x)
    scores = -pipeline.decision_function(x)
    return labels, scores


def _zscore_scores(
    df: pd.DataFrame,
    value_cols: list[str],
    window: int,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    window = max(min(window, len(df)), 3)
    min_periods = max(window // 3, 3)
    score_cols = []
    for col in value_cols:
        series = df[col].astype(float)
        # Use only past values so the current point cannot inflate the baseline.
        history = series.shift(1)
        rolled = history.rolling(window, min_periods=min_periods)
        z = ((series - rolled.mean()) / rolled.std(ddof=0)).abs()
        score_cols.append(z)
    scores = pd.concat(score_cols, axis=1).max(axis=1).fillna(0.0).to_numpy()
    labels = np.where(scores > threshold, -1, 1)
    return labels, scores


def detect_anomalies(
    source: str | Path | pd.DataFrame,
    *,
    timestamp_col: str | None = None,
    value_cols: str | list[str] | None = None,
    method: str = "isolation_forest",
    contamination: float | str = 0.02,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    zscore_window: int = 24,
    zscore_threshold: float = 3.0,
    random_state: int = 42,
    n_neighbors: int = 20,
) -> pd.DataFrame:
    """Detect anomalies in a CSV path or DataFrame.

    Returns a copy of the input with ``anomaly_score`` (higher is more
    anomalous) and ``is_anomaly`` columns added.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")

    if method == "ensemble":
        scored, _ = compare_methods(
            source,
            timestamp_col=timestamp_col,
            value_cols=value_cols,
            contamination=contamination,
            windows=windows,
            lags=lags,
            zscore_window=zscore_window,
            zscore_threshold=zscore_threshold,
            random_state=random_state,
            n_neighbors=n_neighbors,
        )
        return scored

    df, ts_col, values = load_timeseries(source, timestamp_col, value_cols)
    result = df.copy()

    if method == "zscore":
        labels, scores = _zscore_scores(df, values, zscore_window, zscore_threshold)
    else:
        features = make_features(
            df,
            value_cols=values,
            timestamp_col=ts_col,
            windows=windows,
            lags=lags,
        )
        labels, scores = _sklearn_scores(
            features,
            method=method,
            contamination=contamination,
            random_state=random_state,
            n_neighbors=n_neighbors,
        )

    result["anomaly_score"] = scores
    result["is_anomaly"] = labels == -1
    return result


def compare_methods(
    source: str | Path | pd.DataFrame,
    *,
    timestamp_col: str | None = None,
    value_cols: str | list[str] | None = None,
    methods: tuple[str, ...] = COMPARABLE_METHODS,
    contamination: float | str = 0.02,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    lags: tuple[int, ...] = DEFAULT_LAGS,
    zscore_window: int = 24,
    zscore_threshold: float = 3.0,
    random_state: int = 42,
    n_neighbors: int = 20,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run every comparable detector and majority-vote an ensemble flag.

    Returns ``(scored_frame, metrics_table)``. ``metrics_table`` is empty when
    the input has no ``true_anomaly`` column.
    """
    df, _, _ = load_timeseries(source, timestamp_col, value_cols)
    out = df.copy()
    selected = tuple(method for method in methods if method != "ensemble")
    if not selected:
        raise ValueError("compare_methods requires at least one base method.")

    flag_cols: list[str] = []
    score_cols: list[str] = []
    metric_rows: list[dict[str, float | str]] = []
    for method in selected:
        scored = detect_anomalies(
            df,
            timestamp_col=timestamp_col,
            value_cols=value_cols,
            method=method,
            contamination=contamination,
            windows=windows,
            lags=lags,
            zscore_window=zscore_window,
            zscore_threshold=zscore_threshold,
            random_state=random_state,
            n_neighbors=n_neighbors,
        )
        flag_col = f"is_anomaly_{method}"
        score_col = f"anomaly_score_{method}"
        out[flag_col] = scored["is_anomaly"]
        out[score_col] = scored["anomaly_score"]
        flag_cols.append(flag_col)
        score_cols.append(score_col)
        if "true_anomaly" in scored.columns:
            metric_rows.append({"method": method, **evaluate_detections(scored)})

    votes = out[flag_cols].astype(int)
    majority = max((len(flag_cols) + 1) // 2, 1)
    out["is_anomaly"] = votes.sum(axis=1) >= majority
    out["anomaly_score"] = out[score_cols].mean(axis=1)
    if "true_anomaly" in out.columns:
        metric_rows.append({"method": "ensemble", **evaluate_detections(out)})
    return out, pd.DataFrame(metric_rows)


def evaluate_detections(
    df: pd.DataFrame,
    truth_col: str = "true_anomaly",
) -> dict[str, float]:
    """Compute precision, recall, and F1 when a ground-truth column is present."""
    from sklearn.metrics import (
        f1_score,
        precision_score,
        recall_score,
    )

    if truth_col not in df.columns:
        raise ValueError(f"Ground-truth column {truth_col!r} is missing.")
    y_true = df[truth_col].astype(int).to_numpy()
    y_pred = df["is_anomaly"].astype(int).to_numpy()
    return {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "n_true": float(y_true.sum()),
        "n_pred": float(y_pred.sum()),
    }


def plot_anomalies(
    df: pd.DataFrame,
    timestamp_col: str | None,
    value_col: str,
    output: str | Path | None = None,
) -> None:
    """Plot the series with detected anomalies highlighted."""
    import matplotlib.pyplot as plt

    x = df[timestamp_col] if timestamp_col else df.index
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(x, df[value_col], color="steelblue", linewidth=1.0, label=value_col)
    flagged = df[df["is_anomaly"]]
    ax.scatter(
        flagged[timestamp_col] if timestamp_col else flagged.index,
        flagged[value_col],
        color="crimson",
        s=28,
        zorder=3,
        label="anomaly",
    )
    ax.set_title("Time series anomaly detection")
    ax.set_xlabel(timestamp_col or "index")
    ax.set_ylabel(value_col)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    if output:
        fig.savefig(output, dpi=120)
    else:
        plt.show()
    plt.close(fig)


def _parse_int_tuple(raw: str | None, default: tuple[int, ...]) -> tuple[int, ...]:
    if raw is None or raw.strip() == "":
        return default
    return tuple(int(part.strip()) for part in raw.split(",") if part.strip())


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Detect anomalies in a time series CSV with pandas and sklearn.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        help="Input CSV path. Omit when using --sample.",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Generate and score the built-in sample series instead of reading --csv.",
    )
    parser.add_argument("--timestamp-col", default=None, help="Timestamp column name.")
    parser.add_argument(
        "--value-cols",
        default=None,
        help="Comma-separated numeric columns to score (default: all numeric).",
    )
    parser.add_argument(
        "--method",
        choices=METHODS,
        default="isolation_forest",
        help="Detection method.",
    )
    parser.add_argument(
        "--contamination",
        default="0.02",
        help="Expected anomaly fraction, or 'auto' for Isolation Forest / LOF.",
    )
    parser.add_argument("--windows", default="3,12,24", help="Rolling windows.")
    parser.add_argument("--lags", default="1,2,3", help="Lag offsets.")
    parser.add_argument("--zscore-window", type=int, default=24)
    parser.add_argument("--zscore-threshold", type=float, default=3.0)
    parser.add_argument("--n-neighbors", type=int, default=20)
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Run every detector and majority-vote an ensemble flag.",
    )
    parser.add_argument(
        "--anomalies-only",
        action="store_true",
        help="Write only rows flagged as anomalies.",
    )
    parser.add_argument(
        "--write-sample",
        type=Path,
        help="Write the labeled sample CSV to this path and exit.",
    )
    parser.add_argument("--output", type=Path, default=Path("anomalies.csv"))
    parser.add_argument(
        "--plot",
        type=Path,
        nargs="?",
        const=Path("anomaly_plot.png"),
        help="Optional path for a PNG plot of detections.",
    )
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.write_sample is not None:
        write_sample_csv(args.write_sample, random_state=args.random_state)
        print(f"Wrote sample CSV {args.write_sample}.")
        return 0

    if args.sample:
        source: str | Path | pd.DataFrame = generate_sample_timeseries(
            random_state=args.random_state
        )
    elif args.csv is not None:
        source = args.csv
    else:
        print("Provide --csv PATH, --sample, or --write-sample PATH.", file=sys.stderr)
        return 2

    contamination: float | str
    if args.contamination == "auto":
        contamination = "auto"
    else:
        contamination = float(args.contamination)

    value_cols = None
    if args.value_cols:
        value_cols = [
            part.strip() for part in args.value_cols.split(",") if part.strip()
        ]

    common = {
        "timestamp_col": args.timestamp_col,
        "value_cols": value_cols,
        "contamination": contamination,
        "windows": _parse_int_tuple(args.windows, DEFAULT_WINDOWS),
        "lags": _parse_int_tuple(args.lags, DEFAULT_LAGS),
        "zscore_window": args.zscore_window,
        "zscore_threshold": args.zscore_threshold,
        "random_state": args.random_state,
        "n_neighbors": args.n_neighbors,
    }
    metrics_table = pd.DataFrame()
    if args.compare or args.method == "ensemble":
        result, metrics_table = compare_methods(source, **common)
    else:
        result = detect_anomalies(source, method=args.method, **common)

    to_write = result.loc[result["is_anomaly"]] if args.anomalies_only else result
    to_write.to_csv(args.output, index=False)
    n_flags = int(result["is_anomaly"].sum())
    print(f"Wrote {args.output} with {n_flags} anomal{'y' if n_flags == 1 else 'ies'}.")

    if not metrics_table.empty:
        print(metrics_table.to_string(index=False))
    elif "true_anomaly" in result.columns:
        metrics = evaluate_detections(result)
        print(
            "Ground truth: "
            f"precision={metrics['precision']:.3f} "
            f"recall={metrics['recall']:.3f} "
            f"f1={metrics['f1']:.3f} "
            f"(true={int(metrics['n_true'])}, predicted={int(metrics['n_pred'])})"
        )

    if args.plot is not None:
        _, ts_col, values = load_timeseries(result, args.timestamp_col, value_cols)
        plot_anomalies(result, ts_col, values[0], args.plot)
        print(f"Wrote plot {args.plot}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
