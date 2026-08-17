from __future__ import annotations

from typing import TYPE_CHECKING

from detect import (
    COMPARABLE_METHODS,
    compare_methods,
    detect_anomalies,
    evaluate_detections,
    generate_sample_timeseries,
    load_timeseries,
    main,
    make_features,
    write_sample_csv,
)
import numpy as np
import pytest

import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path


@pytest.fixture
def sample() -> pd.DataFrame:
    return generate_sample_timeseries(periods=720, random_state=42)


def test_sample_contains_labeled_anomalies(sample: pd.DataFrame) -> None:
    assert sample["true_anomaly"].sum() >= 8
    assert sample["timestamp"].is_monotonic_increasing
    assert sample["value"].notna().all()


def test_csv_roundtrip(tmp_path: Path, sample: pd.DataFrame) -> None:
    path = tmp_path / "series.csv"
    sample.to_csv(path, index=False)
    loaded, ts_col, value_cols = load_timeseries(path)
    assert ts_col == "timestamp"
    assert value_cols == ["value"]
    assert len(loaded) == len(sample)


def test_infer_columns_without_names(tmp_path: Path) -> None:
    path = tmp_path / "custom.csv"
    pd.DataFrame(
        {
            "ds": pd.date_range("2024-01-01", periods=40, freq="h"),
            "sensor": range(40),
        }
    ).to_csv(path, index=False)
    _, ts_col, value_cols = load_timeseries(path)
    assert ts_col == "ds"
    assert value_cols == ["sensor"]


def test_make_features_includes_lags_and_calendar(sample: pd.DataFrame) -> None:
    features = make_features(sample, ["value"], timestamp_col="timestamp")
    assert "value_lag_1" in features.columns
    assert "value_roll_mean_24" in features.columns
    assert "hour" in features.columns
    assert "value_hour_resid" in features.columns
    assert features.isna().sum().sum() == 0


@pytest.mark.parametrize("method", list(COMPARABLE_METHODS))
def test_every_method_returns_flags(sample: pd.DataFrame, method: str) -> None:
    scored = detect_anomalies(
        sample,
        method=method,
        contamination=0.03,
        random_state=42,
    )
    assert len(scored) == len(sample)
    assert scored["is_anomaly"].any()
    assert scored["anomaly_score"].notna().all()


@pytest.mark.parametrize(
    "method",
    ["isolation_forest", "local_outlier_factor", "zscore"],
)
def test_methods_flag_injected_spikes(sample: pd.DataFrame, method: str) -> None:
    scored = detect_anomalies(
        sample,
        method=method,
        contamination=0.03,
        random_state=42,
    )
    assert scored["is_anomaly"].any()
    metrics = evaluate_detections(scored)
    assert metrics["recall"] >= 0.5
    assert metrics["n_pred"] > 0


def test_isolation_forest_recovers_most_true_anomalies(sample: pd.DataFrame) -> None:
    scored = detect_anomalies(
        sample,
        method="isolation_forest",
        contamination=0.03,
        random_state=42,
    )
    metrics = evaluate_detections(scored)
    assert metrics["recall"] >= 0.7
    assert metrics["precision"] >= 0.4


def test_output_columns_and_reproducibility(sample: pd.DataFrame) -> None:
    first = detect_anomalies(sample, random_state=0)
    second = detect_anomalies(sample, random_state=0)
    assert {"anomaly_score", "is_anomaly"} <= set(first.columns)
    pd.testing.assert_series_equal(first["is_anomaly"], second["is_anomaly"])


def test_missing_timestamp_column_raises(sample: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Timestamp column"):
        detect_anomalies(sample, timestamp_col="not_a_column")


def test_cli_sample_writes_output(tmp_path: Path) -> None:
    output = tmp_path / "anomalies.csv"
    plot = tmp_path / "plot.png"
    code = main(
        [
            "--sample",
            "--output",
            str(output),
            "--plot",
            str(plot),
            "--method",
            "isolation_forest",
        ]
    )
    assert code == 0
    assert output.exists()
    assert plot.exists()
    result = pd.read_csv(output)
    assert result["is_anomaly"].dtype == bool or result["is_anomaly"].isin([0, 1]).all()


def test_write_sample_csv(tmp_path: Path) -> None:
    path = write_sample_csv(tmp_path / "sample_timeseries.csv", periods=120)
    loaded = pd.read_csv(path)
    assert list(loaded.columns) == ["timestamp", "value", "true_anomaly"]
    assert len(loaded) == 120


def test_invalid_method_raises(sample: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="method must be one of"):
        detect_anomalies(sample, method="not-a-method")


def test_cli_requires_input() -> None:
    assert main([]) == 2


def test_cli_write_sample(tmp_path: Path) -> None:
    path = tmp_path / "out.csv"
    assert main(["--write-sample", str(path)]) == 0
    assert path.exists()
    assert len(pd.read_csv(path)) == 720


def test_cli_csv_and_anomalies_only(tmp_path: Path, sample: pd.DataFrame) -> None:
    source = tmp_path / "input.csv"
    sample.to_csv(source, index=False)
    output = tmp_path / "flags.csv"
    code = main(
        [
            "--csv",
            str(source),
            "--output",
            str(output),
            "--anomalies-only",
            "--method",
            "zscore",
        ]
    )
    assert code == 0
    flagged = pd.read_csv(output)
    assert len(flagged) >= 1
    assert flagged["is_anomaly"].all()


def test_compare_methods_includes_all_detectors(sample: pd.DataFrame) -> None:
    scored, metrics = compare_methods(sample, contamination=0.03, random_state=42)
    for method in COMPARABLE_METHODS:
        assert f"is_anomaly_{method}" in scored.columns
    assert scored["is_anomaly"].any()
    assert set(metrics["method"]) == set(COMPARABLE_METHODS) | {"ensemble"}
    ensemble_recall = float(
        metrics.loc[metrics["method"] == "ensemble", "recall"].iloc[0]
    )
    assert ensemble_recall >= 0.5


def test_ensemble_method(sample: pd.DataFrame) -> None:
    scored = detect_anomalies(sample, method="ensemble", contamination=0.03)
    metrics = evaluate_detections(scored)
    assert metrics["n_pred"] > 0
    assert metrics["recall"] >= 0.5


def test_evaluate_requires_truth(sample: pd.DataFrame) -> None:
    scored = detect_anomalies(sample.drop(columns=["true_anomaly"]))
    with pytest.raises(ValueError, match="Ground-truth column"):
        evaluate_detections(scored)


def test_multivariate_value_columns() -> None:
    n = 200
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2024-01-01", periods=n, freq="h"),
            "a": rng.normal(0, 1, n),
            "b": rng.normal(0, 1, n),
        }
    )
    df.loc[50, "a"] = 12.0
    df.loc[80, "b"] = -11.0
    scored = detect_anomalies(df, value_cols=["a", "b"], contamination=0.03)
    assert scored.loc[[50, 80], "is_anomaly"].any()


def test_cli_compare(tmp_path: Path, sample: pd.DataFrame) -> None:
    source = tmp_path / "input.csv"
    sample.to_csv(source, index=False)
    output = tmp_path / "all.csv"
    code = main(["--csv", str(source), "--compare", "--output", str(output)])
    assert code == 0
    result = pd.read_csv(output)
    assert "is_anomaly_isolation_forest" in result.columns
    assert "is_anomaly_zscore" in result.columns
