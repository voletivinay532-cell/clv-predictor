"""Holdout evaluation for the CLV model.

Fit the model on everything before a cutoff, then predict the last N days and
compare the predictions with what actually happened.

    python evaluation.py                # 90-day holdout on the built-in sample data
    python evaluation.py --days 60
    python evaluation.py --csv my_transactions.csv

Writes evaluation_results.json next to this file and prints a readable report.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor

import app as clv

warnings.filterwarnings("ignore")

HORIZONS = (6, 12)


def load_transactions(csv_path: str | None) -> pd.DataFrame:
    if csv_path:
        tx, notes = clv.load_transactions(csv_path)
        for note in notes:
            print(note)
        return tx
    return clv.generate_sample_transactions(1200, 7)


def holdout_split(tx: pd.DataFrame, holdout_days: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    cutoff = tx["transaction_date"].max() - pd.Timedelta(days=holdout_days)
    calibration = tx[tx["transaction_date"] <= cutoff].copy()
    holdout = tx[tx["transaction_date"] > cutoff].copy()
    return calibration, holdout, cutoff


def predict_holdout(calibration: pd.DataFrame, cutoff: pd.Timestamp, holdout_days: int) -> pd.DataFrame:
    """Expected purchases and spend per customer over the holdout window."""
    summary = clv.build_summary(calibration)
    bgf = clv._fit_beta_geo(summary["frequency"], summary["recency"], summary["T"])
    repeat = summary[summary["frequency"] > 0]
    ggf = clv._fit_gamma_gamma(repeat["frequency"], repeat["monetary_value"])

    population_value = float(repeat["monetary_value"].mean())
    expected_value = np.asarray(
        ggf.conditional_expected_average_profit(summary["frequency"], summary["monetary_value"])
    )
    expected_value = np.where(summary["frequency"].to_numpy() <= 0, population_value, expected_value)

    predictions = pd.DataFrame(
        {
            "predicted_purchases": np.asarray(
                bgf.conditional_expected_number_of_purchases_up_to_time(
                    holdout_days, summary["frequency"], summary["recency"], summary["T"]
                )
            ),
            "expected_order_value": np.clip(expected_value, 0.01, None),
            "p_alive": np.asarray(
                bgf.conditional_probability_alive(summary["frequency"], summary["recency"], summary["T"])
            ),
            "frequency": summary["frequency"],
        }
    )
    predictions["predicted_spend"] = predictions["predicted_purchases"] * predictions["expected_order_value"]
    return predictions


def rfm_features(tx: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    """Per-customer features computed only from transactions up to `as_of`."""
    history = tx[tx["transaction_date"] <= as_of]
    if history.empty:
        return pd.DataFrame()
    grouped = history.groupby("customer_id")
    features = pd.DataFrame(
        {
            "recency_days": (as_of - grouped["transaction_date"].max()).dt.days,
            "tenure_days": (as_of - grouped["transaction_date"].min()).dt.days,
            "n_transactions": grouped["transaction_date"].nunique(),
            "total_spend": grouped["amount"].sum(),
            "avg_order_value": grouped["amount"].mean(),
            "max_order_value": grouped["amount"].max(),
            "n_distinct_months": history.assign(month=history["transaction_date"].dt.to_period("M"))
            .groupby("customer_id")["month"]
            .nunique(),
        }
    )
    recent = history[history["transaction_date"] > as_of - pd.Timedelta(days=90)]
    recent_grouped = recent.groupby("customer_id")
    features["orders_last_90d"] = recent_grouped["transaction_date"].nunique().reindex(features.index).fillna(0)
    features["spend_last_90d"] = recent_grouped["amount"].sum().reindex(features.index).fillna(0)
    features["avg_gap_days"] = features["tenure_days"] / features["n_transactions"].clip(lower=1)
    features["spend_per_day"] = features["total_spend"] / features["tenure_days"].clip(lower=1)
    return features.fillna(0.0)


BOOSTED_LABEL = "Gradient boosting (RFM features)"


def boosted_holdout(
    calibration: pd.DataFrame, cutoff: pd.Timestamp, holdout_days: int, scored_index: pd.Index
) -> pd.Series:
    """Train a gradient-boosted model on an inner window, then predict the holdout.

    Features are built as of the inner cutoff and the target is the spend in the
    window that follows it, so the model never sees the holdout it is scored on.
    """
    inner_cut = cutoff - pd.Timedelta(days=holdout_days)
    train_features = rfm_features(calibration, inner_cut)
    if len(train_features) < 50:
        return pd.Series(0.0, index=scored_index)

    inner_window = calibration[
        (calibration["transaction_date"] > inner_cut) & (calibration["transaction_date"] <= cutoff)
    ]
    target = inner_window.groupby("customer_id")["amount"].sum().reindex(train_features.index).fillna(0.0)

    model = HistGradientBoostingRegressor(
        max_iter=400,
        learning_rate=0.05,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        l2_regularization=1.0,
        random_state=0,
    )
    model.fit(train_features, target)

    predict_features = rfm_features(calibration, cutoff).reindex(scored_index).fillna(0.0)
    predictions = np.clip(model.predict(predict_features), 0.0, None)
    return pd.Series(predictions, index=scored_index)


def previous_window_spend(calibration: pd.DataFrame, cutoff: pd.Timestamp, holdout_days: int) -> pd.Series:
    """Baseline 1: assume the next window looks like the previous one."""
    window = calibration[calibration["transaction_date"] > cutoff - pd.Timedelta(days=holdout_days)]
    return window.groupby("customer_id")["amount"].sum()


def historical_mean_spend(calibration: pd.DataFrame, cutoff: pd.Timestamp, holdout_days: int) -> float:
    """Baseline 2: give every customer the average spend per customer, scaled to the holdout length."""
    observed_days = max((cutoff - calibration["transaction_date"].min()).days, 1)
    total = float(calibration["amount"].sum())
    customers = calibration["customer_id"].nunique()
    return total / customers * holdout_days / observed_days


def evaluate(tx: pd.DataFrame, holdout_days: int) -> dict:
    calibration, holdout, cutoff = holdout_split(tx, holdout_days)
    if calibration["transaction_date"].max() <= calibration["transaction_date"].min():
        raise SystemExit("Not enough history for a holdout split.")

    predictions = predict_holdout(calibration, cutoff, holdout_days)
    actual = holdout.groupby("customer_id").agg(
        actual_purchases=("transaction_date", "nunique"), actual_spend=("amount", "sum")
    )

    frame = predictions.join(actual, how="left").fillna({"actual_purchases": 0, "actual_spend": 0})
    frame["baseline_spend"] = previous_window_spend(calibration, cutoff, holdout_days).reindex(frame.index).fillna(0)
    frame["mean_spend"] = historical_mean_spend(calibration, cutoff, holdout_days)
    frame["zero_spend"] = 0.0
    frame["boosted_spend"] = boosted_holdout(calibration, cutoff, holdout_days, frame.index)

    # Only customers seen during calibration can be scored.
    predicted_total = float(frame["predicted_spend"].sum())
    actual_total = float(frame["actual_spend"].sum())
    baseline_total = float(frame["baseline_spend"].sum())

    spearman = stats.spearmanr(frame["predicted_spend"], frame["actual_spend"])
    pearson = stats.pearsonr(frame["predicted_spend"], frame["actual_spend"])

    # Purchase-count calibration: predicted vs actual, overall and by predicted decile.
    frame["decile"] = pd.qcut(frame["predicted_purchases"].rank(method="first"), 10, labels=False) + 1
    deciles = (
        frame.groupby("decile")
        .agg(
            customers=("predicted_purchases", "size"),
            predicted_purchases=("predicted_purchases", "sum"),
            actual_purchases=("actual_purchases", "sum"),
            predicted_spend=("predicted_spend", "sum"),
            actual_spend=("actual_spend", "sum"),
        )
        .reset_index()
    )
    deciles["purchase_ratio"] = deciles["predicted_purchases"] / deciles["actual_purchases"].replace(0, np.nan)

    top_decile = frame[frame["decile"] == 10]
    lift = float(top_decile["actual_spend"].mean() / frame["actual_spend"].mean()) if frame["actual_spend"].mean() else float("nan")

    comparisons = {}
    for label, column in (
        ("BG/NBD + Gamma-Gamma", "predicted_spend"),
        (BOOSTED_LABEL, "boosted_spend"),
        ("Historical mean per customer", "mean_spend"),
        ("Previous 90 days repeated", "baseline_spend"),
        ("Predict zero", "zero_spend"),
    ):
        series = frame[column]
        total = float(series.sum())
        rho = (
            stats.spearmanr(series, frame["actual_spend"]).statistic
            if series.nunique() > 1
            else float("nan")
        )
        top = frame.assign(score=series).nlargest(max(1, int(round(len(frame) * 0.1))), "score")
        comparisons[label] = {
            "mae": round(float(np.mean(np.abs(series - frame["actual_spend"]))), 2),
            "spearman": round(float(rho), 3) if series.nunique() > 1 else None,
            "predicted_total": round(total, 2),
            "ratio_predicted_to_actual": round(total / actual_total, 3) if actual_total else None,
            "top_decile_actual_spend": round(float(top["actual_spend"].sum()), 2),
            "top_decile_lift": round(
                float(top["actual_spend"].mean() / frame["actual_spend"].mean()), 2
            )
            if frame["actual_spend"].mean()
            else None,
        }

    metrics = {
        "holdout_days": holdout_days,
        "calibration_rows": int(len(calibration)),
        "holdout_rows": int(len(holdout)),
        "customers_scored": int(len(frame)),
        "customers_buying_in_holdout": int((frame["actual_purchases"] > 0).sum()),
        "cutoff_date": str(cutoff.date()),
        "holdout_end": str(tx["transaction_date"].max().date()),
        "predicted_spend_total": round(predicted_total, 2),
        "actual_spend_total": round(actual_total, 2),
        "baseline_spend_total": round(baseline_total, 2),
        "spend_ratio_predicted_to_actual": round(predicted_total / actual_total, 3) if actual_total else None,
        "spend_ratio_baseline_to_actual": round(baseline_total / actual_total, 3) if actual_total else None,
        "spend_mae": round(float(np.mean(np.abs(frame["predicted_spend"] - frame["actual_spend"]))), 2),
        "baseline_spend_mae": round(float(np.mean(np.abs(frame["baseline_spend"] - frame["actual_spend"]))), 2),
        "spend_spearman": round(float(spearman.statistic), 3),
        "spend_spearman_p": float(spearman.pvalue),
        "spend_pearson": round(float(pearson.statistic), 3),
        "predicted_purchases_total": round(float(frame["predicted_purchases"].sum()), 1),
        "actual_purchases_total": int(frame["actual_purchases"].sum()),
        "purchase_ratio_predicted_to_actual": round(
            float(frame["predicted_purchases"].sum() / max(frame["actual_purchases"].sum(), 1)), 3
        ),
        "purchase_mae": round(float(np.mean(np.abs(frame["predicted_purchases"] - frame["actual_purchases"]))), 3),
        "top_decile_actual_spend_lift": round(lift, 2),
        "top_decile_share_of_actual_spend": round(
            float(top_decile["actual_spend"].sum() / actual_total), 3
        )
        if actual_total
        else None,
    }
    metrics["baselines"] = comparisons
    return {"metrics": metrics, "deciles": deciles.to_dict(orient="records"), "frame": frame}


def snapshot_numbers(tx: pd.DataFrame) -> dict:
    """The headline numbers the README quotes, from the current snapshot."""
    table, method, note = clv.build_customer_table(tx, HORIZONS, 0.10)
    clv_col = "clv_12m"
    total = float(table[clv_col].sum())
    decile_cut = int(round(len(table) * 0.1))
    top = table.nlargest(decile_cut, clv_col)
    segments = (
        table.groupby("segment")[clv_col].sum().sort_values(ascending=False) / total
    ).round(3)
    return {
        "model": method,
        "customers": int(len(table)),
        "transactions": int(len(tx)),
        "median_clv_12m": round(float(table[clv_col].median()), 2),
        "mean_clv_12m": round(float(table[clv_col].mean()), 2),
        "total_clv_12m": round(total, 2),
        "top_decile_share_of_clv": round(float(top[clv_col].sum() / total), 3),
        "top_segment": segments.index[0],
        "top_segment_share_of_clv": float(segments.iloc[0]),
        "segment_share_of_clv": segments.to_dict(),
        "top_decile_share_of_revenue_history": round(
            float(table.nlargest(decile_cut, "total_revenue")["total_revenue"].sum() / table["total_revenue"].sum()),
            3,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", help="transactions CSV to evaluate instead of the built-in sample")
    parser.add_argument("--days", type=int, default=90, help="holdout window in days (default 90)")
    args = parser.parse_args()

    tx = load_transactions(args.csv)
    result = evaluate(tx, args.days)
    snapshot = snapshot_numbers(tx)

    metrics = result["metrics"]
    print("=" * 72)
    print(f"HOLDOUT EVALUATION  ({metrics['holdout_days']}-day window)")
    print("=" * 72)
    print(f"calibration: {metrics['calibration_rows']:,} transactions up to {metrics['cutoff_date']}")
    print(f"holdout:     {metrics['holdout_rows']:,} transactions to {metrics['holdout_end']}")
    print(f"customers scored: {metrics['customers_scored']:,} "
          f"({metrics['customers_buying_in_holdout']:,} bought in the holdout)")
    print()
    print("SPEND (per customer over the holdout window)")
    print(f"  total predicted / actual        {metrics['predicted_spend_total']:>12,.0f} / {metrics['actual_spend_total']:,.0f}"
          f"   ratio {metrics['spend_ratio_predicted_to_actual']}")
    print(f"  naive baseline / actual         {metrics['baseline_spend_total']:>12,.0f} / {metrics['actual_spend_total']:,.0f}"
          f"   ratio {metrics['spend_ratio_baseline_to_actual']}")
    print(f"  MAE model / naive baseline      {metrics['spend_mae']:>12,.1f} / {metrics['baseline_spend_mae']:,.1f}")
    print(f"  Spearman rank correlation       {metrics['spend_spearman']:>12.3f}  (p={metrics['spend_spearman_p']:.2g})")
    print(f"  Pearson correlation             {metrics['spend_pearson']:>12.3f}")
    print(f"  top-decile actual spend lift    {metrics['top_decile_actual_spend_lift']:>12.2f}x"
          f"   ({metrics['top_decile_share_of_actual_spend'] * 100:.1f}% of holdout spend)")
    print()
    print("PURCHASE COUNTS")
    print(f"  total predicted / actual        {metrics['predicted_purchases_total']:>12,.1f} / {metrics['actual_purchases_total']:,}"
          f"   ratio {metrics['purchase_ratio_predicted_to_actual']}")
    print(f"  MAE per customer                {metrics['purchase_mae']:>12.3f}")
    print()
    print("MODEL VS BASELINES (same customers, same holdout window)")
    print(f"  {'method':<30} {'MAE':>10} {'spearman':>9} {'pred/actual':>12} {'top-decile lift':>16}")
    for label, row in metrics["baselines"].items():
        rho = "n/a" if row["spearman"] is None else f"{row['spearman']:.3f}"
        print(f"  {label:<30} {row['mae']:>10,.1f} {rho:>9} {row['ratio_predicted_to_actual']:>12} "
              f"{row['top_decile_lift']:>15.2f}x")
    print()
    print("CALIBRATION BY PREDICTED DECILE (1 = lowest expected purchases)")
    print(f"  {'decile':>6} {'customers':>10} {'predicted':>10} {'actual':>8} {'ratio':>7}")
    for row in result["deciles"]:
        print(f"  {row['decile']:>6} {row['customers']:>10} {row['predicted_purchases']:>10.1f} "
              f"{row['actual_purchases']:>8} {row['purchase_ratio'] if row['purchase_ratio'] == row['purchase_ratio'] else float('nan'):>7.2f}")
    print()
    print("=" * 72)
    print("CURRENT SNAPSHOT (what the README quotes)")
    print("=" * 72)
    for key, value in snapshot.items():
        if key != "segment_share_of_clv":
            print(f"  {key:<34} {value}")
    print(f"  {'segment_share_of_clv':<34} {json.dumps(snapshot['segment_share_of_clv'])}")

    out = {"metrics": metrics, "deciles": result["deciles"], "snapshot": snapshot}
    Path("evaluation_results.json").write_text(json.dumps(out, indent=2))
    print("\nwrote evaluation_results.json")


if __name__ == "__main__":
    main()
