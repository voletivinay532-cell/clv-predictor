"""Tests for the CLV app: data generation, model output, CSV cleaning, segments."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app  # noqa: E402
import evaluation  # noqa: E402


def csv_bytes(frame: pd.DataFrame) -> io.BytesIO:
    return io.BytesIO(frame.to_csv(index=False).encode("utf-8"))


# --------------------------------------------------------------------------- sample data
def test_sample_generator_shape():
    tx = app.generate_sample_transactions(150, seed=3)
    assert list(tx.columns) == ["customer_id", "transaction_date", "amount", "channel"]
    assert len(tx) > 100
    assert tx["customer_id"].nunique() > 50
    assert (tx["amount"] > 0).all()
    assert tx["transaction_date"].is_monotonic_increasing
    assert tx["transaction_date"].max() - tx["transaction_date"].min() <= pd.Timedelta(days=730)


def test_sample_generator_is_deterministic():
    first = app.generate_sample_transactions(80, seed=11)
    second = app.generate_sample_transactions(80, seed=11)
    pd.testing.assert_frame_equal(first, second)


def test_sample_generator_seed_changes_data():
    first = app.generate_sample_transactions(80, seed=1)
    second = app.generate_sample_transactions(80, seed=2)
    assert not first.equals(second)


# --------------------------------------------------------------------------- model
def test_customer_table_shape_and_ranges():
    tx = app.generate_sample_transactions(300, seed=5)
    table, method, note = app.build_customer_table(tx, (6, 12), 0.10)

    assert len(table) > 100
    assert table["customer_id"].is_unique
    for column in (
        "clv_6m",
        "clv_12m",
        "purchases_12m",
        "p_alive",
        "expected_avg_order",
        "segment",
        "n_transactions",
        "avg_order_value",
        "total_revenue",
    ):
        assert column in table.columns
    assert table[["clv_6m", "clv_12m", "purchases_12m", "expected_avg_order"]].notna().all().all()
    assert (table["clv_12m"] >= 0).all()
    assert (table["purchases_12m"] >= 0).all()
    assert table["p_alive"].between(0, 1).all()
    assert table["segment"].isin(app.SEGMENT_ORDER).all()
    assert isinstance(method, str) and method
    assert isinstance(note, str)


def test_horizon_columns_and_ordering():
    tx = app.generate_sample_transactions(250, seed=2)
    table, _, _ = app.build_customer_table(tx, (3, 6, 12), 0.05)
    assert {"clv_3m", "clv_6m", "clv_12m"} <= set(table.columns)
    assert (table["clv_12m"] >= table["clv_6m"] - 1e-6).all()
    assert (table["clv_6m"] >= table["clv_3m"] - 1e-6).all()


def test_discount_rate_lowers_clv():
    tx = app.generate_sample_transactions(250, seed=2)
    undiscounted, _, _ = app.build_customer_table(tx, (12,), 0.0)
    discounted, _, _ = app.build_customer_table(tx, (12,), 0.30)
    assert discounted["clv_12m"].sum() < undiscounted["clv_12m"].sum()


def test_heuristic_fallback_is_sane():
    tx = app.generate_sample_transactions(150, seed=9)
    summary = app.build_summary(tx)
    out = app._heuristic(summary, (6, 12), 0.10)

    assert out["clv_12m"].notna().all()
    assert (out["clv_12m"] >= 0).all()
    assert out["p_alive"].between(0, 1).all()
    one_time_buyers = out[out["frequency"] == 0]
    assert len(one_time_buyers) > 0
    assert (one_time_buyers["clv_12m"] > 0).any()


def test_few_customers_falls_back_with_a_reason():
    tx = app.generate_sample_transactions(40, seed=4)
    keep = tx["customer_id"].drop_duplicates().head(12)
    small = tx[tx["customer_id"].isin(keep)]
    table, method, note = app.build_customer_table(small, (12,), 0.10)
    assert "Heuristic" in method
    assert "too few" in note
    assert (table["clv_12m"] >= 0).all()


# --------------------------------------------------------------------------- upload path
def _alias_frame(customers: int = 12) -> pd.DataFrame:
    rows = []
    for index in range(customers):
        rows.append({"Customer": f"C{index:02d}", "Order Date": "2026-01-05", "Revenue": 120.0 + index})
        rows.append({"Customer": f"C{index:02d}", "Order Date": "2026-02-10", "Revenue": 90.0 + index})
    rows.append({"Customer": "C00", "Order Date": "not-a-date", "Revenue": 50.0})
    rows.append({"Customer": "C01", "Order Date": "2026-03-01", "Revenue": -10.0})
    return pd.DataFrame(rows)


def test_upload_maps_aliases_and_drops_bad_rows():
    tx, notes = app.load_transactions(csv_bytes(_alias_frame()))
    assert list(tx.columns) == ["customer_id", "transaction_date", "amount"]
    assert len(tx) == 24
    assert tx["customer_id"].nunique() == 12
    assert (tx["amount"] > 0).all()
    assert notes and "Dropped 2 rows" in notes[0]


def test_upload_missing_column_raises():
    frame = pd.DataFrame({"customer_id": ["A"], "amount": [10.0]})
    with pytest.raises(ValueError, match="Missing required column"):
        app.load_transactions(csv_bytes(frame))


def test_upload_needs_enough_customers():
    frame = pd.DataFrame(
        {"customer_id": ["A", "B"], "transaction_date": ["2026-01-01", "2026-01-02"], "amount": [10.0, 20.0]}
    )
    with pytest.raises(ValueError, match="at least 10"):
        app.load_transactions(csv_bytes(frame))


def test_upload_ignores_extra_columns():
    frame = _alias_frame()
    frame["Channel"] = "Online"
    tx, _ = app.load_transactions(csv_bytes(frame))
    assert list(tx.columns) == ["customer_id", "transaction_date", "amount"]


def test_uploaded_data_can_be_scored():
    tx, _ = app.load_transactions(csv_bytes(_alias_frame()))
    table, method, note = app.build_customer_table(tx, (12,), 0.10)
    assert len(table) == 12
    assert table["clv_12m"].notna().all()


# --------------------------------------------------------------------------- segments
def test_segment_mapping():
    assert app._segment(5, 5, 5) == "Champions"
    assert app._segment(5, 1, 1) == "New / Promising"
    assert app._segment(1, 5, 5) == "Can't Lose"
    assert app._segment(3, 5, 5) == "Loyal"
    assert app._segment(2, 3, 3) == "At Risk"
    assert app._segment(3, 2, 3) == "Needs Attention"
    assert app._segment(1, 1, 1) == "Hibernating"


def test_scores_are_monotonic_and_bounded():
    scores = app._score(pd.Series(range(1, 21)))
    assert scores.is_monotonic_increasing
    assert scores.min() == 1
    assert scores.max() == 5


def test_rfm_table_scores_every_customer():
    tx = app.generate_sample_transactions(120, seed=6)
    rfm = app.rfm_table(tx)
    assert len(rfm) == tx["customer_id"].nunique()
    assert rfm["segment"].isin(app.SEGMENT_ORDER).all()
    for column in ("r_score", "f_score", "m_score"):
        assert rfm[column].between(1, 5).all()


# --------------------------------------------------------------------------- evaluation
def test_holdout_evaluation_runs_and_reports_metrics():
    tx = app.generate_sample_transactions(500, seed=8)
    result = evaluation.evaluate(tx, 90)
    metrics = result["metrics"]

    assert metrics["customers_scored"] > 100
    assert metrics["actual_spend_total"] > 0
    assert metrics["predicted_spend_total"] > 0
    assert -1 <= metrics["spend_spearman"] <= 1
    assert metrics["spend_mae"] >= 0
    assert len(result["deciles"]) == 10


# --------------------------------------------------------------------------- real dataset loader
def test_online_retail_cleaning():
    import load_online_retail

    raw = pd.DataFrame(
        {
            "InvoiceNo": ["10001", "10002", "C10003", "10004", "10005", "10006"],
            "Quantity": [2, -1, 1, 1, 1, 3],
            "InvoiceDate": pd.to_datetime(
                ["2011-01-01", "2011-01-02", "2011-01-03", "2011-01-04", "2011-01-05", "2011-01-06"]
            ),
            "UnitPrice": [10.0, 5.0, 20.0, 0.0, 7.5, 2.0],
            "CustomerID": [1.0, 1.0, 2.0, 2.0, float("nan"), 3.0],
        }
    )
    cleaned = load_online_retail.clean(raw)

    assert list(cleaned.columns) == ["customer_id", "transaction_date", "amount"]
    assert set(cleaned["customer_id"]) == {"1", "3"}
    assert cleaned["amount"].tolist() == [20.0, 6.0]
    assert cleaned["transaction_date"].is_monotonic_increasing


def test_online_retail_cleaning_rejects_unexpected_columns():
    import load_online_retail

    with pytest.raises(SystemExit):
        load_online_retail.clean(pd.DataFrame({"InvoiceNo": ["1"], "Quantity": [1]}))


# --------------------------------------------------------------------------- gradient boosting path
def test_rfm_features_shape():
    tx = app.generate_sample_transactions(400, seed=12)
    cutoff = tx["transaction_date"].max() - pd.Timedelta(days=90)
    calibration = tx[tx["transaction_date"] <= cutoff]
    features = evaluation.rfm_features(calibration, cutoff)

    assert len(features) == calibration["customer_id"].nunique()
    assert features.notna().all().all()
    assert (features["n_transactions"] >= 1).all()
    assert (features["recency_days"] >= 0).all()


def test_boosted_holdout_predictions():
    tx = app.generate_sample_transactions(400, seed=12)
    cutoff = tx["transaction_date"].max() - pd.Timedelta(days=90)
    calibration = tx[tx["transaction_date"] <= cutoff]
    index = pd.Index(calibration["customer_id"].unique())

    predictions = evaluation.boosted_holdout(calibration, cutoff, 90, index)

    assert len(predictions) == len(index)
    assert predictions.notna().all()
    assert (predictions >= 0).all()
    assert predictions.sum() > 0


def test_boosted_model_is_in_the_comparison():
    tx = app.generate_sample_transactions(400, seed=12)
    result = evaluation.evaluate(tx, 90)
    baselines = result["metrics"]["baselines"]

    assert evaluation.BOOSTED_LABEL in baselines
    row = baselines[evaluation.BOOSTED_LABEL]
    assert row["mae"] > 0
    assert row["predicted_total"] > 0
    assert row["top_decile_lift"] >= 0
