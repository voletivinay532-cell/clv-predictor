"""CLV Predictor - customer lifetime value prediction with an interactive dashboard.

Run locally:  streamlit run app.py
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

try:  # optional: the app falls back to a heuristic model if this import fails
    from lifetimes import BetaGeoFitter, GammaGammaFitter
    from lifetimes.utils import summary_data_from_transaction_data

    LIFETIMES_OK = True
    LIFETIMES_ERR = ""
except Exception as exc:  # pragma: no cover
    LIFETIMES_OK = False
    LIFETIMES_ERR = f"{type(exc).__name__}: {exc}"


CURRENCY_SYMBOLS = {"INR (Rs)": "\u20b9", "USD ($)": "$", "EUR (\u20ac)": "\u20ac", "GBP (\u00a3)": "\u00a3"}

SEGMENT_ORDER = [
    "Champions",
    "Loyal",
    "New / Promising",
    "Needs Attention",
    "At Risk",
    "Can't Lose",
    "Hibernating",
]

SEGMENT_COLORS = {
    "Champions": "#34d399",
    "Loyal": "#60a5fa",
    "New / Promising": "#67e8f9",
    "Needs Attention": "#fbbf24",
    "At Risk": "#fb7185",
    "Can't Lose": "#a78bfa",
    "Hibernating": "#94a3b8",
}


# --------------------------------------------------------------------------- data
def generate_sample_transactions(n_customers: int = 1200, seed: int = 7, days: int = 730) -> pd.DataFrame:
    """Simulate a two-year transaction log with uneven, realistic customer behaviour."""
    rng = np.random.default_rng(seed)
    end = pd.Timestamp.today().normalize()
    start = end - pd.Timedelta(days=days)
    channels = ["Online", "Mobile app", "Retail store", "Partner"]
    channel_p = [0.44, 0.26, 0.18, 0.12]
    frames = []
    for i in range(1, n_customers + 1):
        daily_rate = float(rng.lognormal(mean=np.log(0.026), sigma=0.8))
        first_offset = int(rng.integers(0, max(1, days - 60)))
        active_span = int(min(days - first_offset, max(45, rng.exponential(360))))
        n_tx = int(rng.poisson(daily_rate * active_span))
        if n_tx == 0:
            continue
        offsets = first_offset + np.sort(rng.integers(0, active_span, size=n_tx))
        avg_order = float(rng.gamma(shape=4.0, scale=220.0))
        amounts = np.round(np.maximum(40.0, rng.gamma(shape=4.0, scale=avg_order / 4.0, size=n_tx)), 2)
        frames.append(
            pd.DataFrame(
                {
                    "customer_id": f"CUST-{i:04d}",
                    "transaction_date": (start + pd.to_timedelta(offsets, unit="D")).normalize(),
                    "amount": amounts,
                    "channel": rng.choice(channels, size=n_tx, p=channel_p),
                }
            )
        )
    tx = pd.concat(frames, ignore_index=True)
    return tx.sort_values("transaction_date").reset_index(drop=True)


COLUMN_ALIASES = {
    "customer_id": ["customer_id", "customer", "cust_id", "customerid", "id"],
    "transaction_date": ["transaction_date", "date", "order_date", "invoice_date", "purchase_date"],
    "amount": ["amount", "revenue", "value", "total", "order_value", "sales"],
}


def load_transactions(file) -> tuple[pd.DataFrame, list[str]]:
    """Read an uploaded CSV and normalise it to customer_id / transaction_date / amount."""
    raw = pd.read_csv(file)
    normalise = lambda c: str(c).strip().lower().replace(" ", "_").replace("-", "_")
    lower = {normalise(c): c for c in raw.columns}
    mapping = {}
    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lower:
                mapping[target] = lower[alias]
                break
    missing = [t for t in COLUMN_ALIASES if t not in mapping]
    if missing:
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Columns found: {', '.join(map(str, raw.columns))}."
        )
    tx = raw.rename(columns={v: k for k, v in mapping.items()})[
        ["customer_id", "transaction_date", "amount"]
    ].copy()
    tx["transaction_date"] = pd.to_datetime(tx["transaction_date"], errors="coerce")
    tx["amount"] = pd.to_numeric(tx["amount"], errors="coerce")
    before = len(tx)
    tx = tx.dropna(subset=["transaction_date", "amount"])
    tx = tx[tx["amount"] > 0]
    notes = []
    if len(tx) < before:
        notes.append(f"Dropped {before - len(tx):,} rows with unreadable dates or non-positive amounts.")
    tx["customer_id"] = tx["customer_id"].astype(str)
    if tx["customer_id"].nunique() < 10:
        raise ValueError("Need at least 10 distinct customers to fit the model.")
    return tx.sort_values("transaction_date").reset_index(drop=True), notes


# --------------------------------------------------------------------------- model
def _score(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    ranks = series.rank(method="first", ascending=higher_is_better)
    try:
        return (pd.qcut(ranks, 5, labels=False) + 1).astype(int)
    except ValueError:
        return pd.Series(3, index=series.index)


def _segment(r: int, f: int, m: int) -> str:
    if r >= 4 and f >= 4:
        return "Champions"
    if r >= 4 and f <= 2:
        return "New / Promising"
    if r == 3 and f >= 4:
        return "Loyal"
    if r <= 2 and f >= 4:
        return "Can't Lose"
    if r == 3 and f <= 3:
        return "Needs Attention"
    if r <= 2 and f == 3:
        return "At Risk"
    if r <= 2 and f <= 2:
        return "Hibernating"
    return "Loyal" if f >= 3 else "Needs Attention"


def rfm_table(tx: pd.DataFrame) -> pd.DataFrame:
    snapshot = tx["transaction_date"].max() + pd.Timedelta(days=1)
    g = tx.groupby("customer_id")
    rfm = pd.DataFrame(
        {
            "n_transactions": g["transaction_date"].nunique(),
            "avg_order_value": g["amount"].mean(),
            "total_revenue": g["amount"].sum(),
            "recency_days": (snapshot - g["transaction_date"].max()).dt.days,
            "first_purchase": g["transaction_date"].min(),
            "last_purchase": g["transaction_date"].max(),
        }
    )
    rfm["r_score"] = _score(rfm["recency_days"], higher_is_better=False)
    rfm["f_score"] = _score(rfm["n_transactions"])
    rfm["m_score"] = _score(rfm["avg_order_value"])
    rfm["segment"] = [
        _segment(int(r), int(f), int(m))
        for r, f, m in zip(rfm["r_score"], rfm["f_score"], rfm["m_score"])
    ]
    return rfm


def _manual_summary(tx: pd.DataFrame, snapshot: pd.Timestamp) -> pd.DataFrame:
    g = tx.groupby("customer_id")
    first, last = g["transaction_date"].min(), g["transaction_date"].max()
    return pd.DataFrame(
        {
            "frequency": g["transaction_date"].nunique() - 1,
            "recency": (last - first).dt.days,
            "T": (snapshot - first).dt.days,
            "monetary_value": g["amount"].mean(),
        }
    )


def build_summary(tx: pd.DataFrame) -> pd.DataFrame:
    snapshot = tx["transaction_date"].max() + pd.Timedelta(days=1)
    if LIFETIMES_OK:
        summary = summary_data_from_transaction_data(
            tx,
            "customer_id",
            "transaction_date",
            monetary_value_col="amount",
            observation_period_end=snapshot,
            freq="D",
        )
    else:
        summary = _manual_summary(tx, snapshot)
    summary = summary[summary["T"] > 0].copy()
    summary["monetary_value"] = summary["monetary_value"].fillna(0.0)
    return summary


PENALIZER_SEQUENCE = (0.01, 0.1, 1.0)


def _fit_beta_geo(frequency, recency, T):
    """Fit BG/NBD, tightening the regularisation until the fit converges.

    Messy real transaction logs (one-off buyers, long observation windows) can
    fail to converge at the default penaliser, so we try stronger ones.
    """
    last_error = None
    for penalizer in PENALIZER_SEQUENCE:
        try:
            model = BetaGeoFitter(penalizer_coef=penalizer)
            model.fit(frequency, recency, T)
            return model
        except Exception as exc:
            last_error = exc
    raise last_error


def _fit_gamma_gamma(frequency, monetary_value):
    last_error = None
    for penalizer in PENALIZER_SEQUENCE:
        try:
            model = GammaGammaFitter(penalizer_coef=penalizer)
            model.fit(frequency, monetary_value)
            return model
        except Exception as exc:
            last_error = exc
    raise last_error


def _probabilistic(summary: pd.DataFrame, horizons: tuple[int, ...], discount_rate: float) -> pd.DataFrame:
    out = summary.copy()
    bgf = _fit_beta_geo(out["frequency"], out["recency"], out["T"])
    repeat = out[out["frequency"] > 0]
    ggf = _fit_gamma_gamma(repeat["frequency"], repeat["monetary_value"])
    f, r, t = out["frequency"], out["recency"], out["T"]
    out["p_alive"] = np.asarray(bgf.conditional_probability_alive(f, r, t))

    # Gamma-Gamma is fitted on repeat buyers only. For one-time buyers it can return a
    # degenerate (even negative) expected order value, so they get the fitted mean instead.
    population_value = float(repeat["monetary_value"].mean()) if len(repeat) else 1.0
    expected_value = np.asarray(ggf.conditional_expected_average_profit(f, out["monetary_value"]))
    single_buyer = out["frequency"].to_numpy() <= 0
    expected_value = np.where(single_buyer, population_value, expected_value)
    out["expected_avg_order"] = np.clip(expected_value, 0.01, None)

    for h in horizons:
        days = h * 30.44
        purchases = np.asarray(
            bgf.conditional_expected_number_of_purchases_up_to_time(days, f, r, t)
        )
        out[f"purchases_{h}m"] = purchases
        clv = np.asarray(
            ggf.customer_lifetime_value(
                bgf, f, r, t, out["monetary_value"], time=h, discount_rate=discount_rate, freq="D"
            )
        )
        if single_buyer.any():
            discount_factor = float(
                np.mean([1.0 / (1.0 + discount_rate) ** (m / 12.0) for m in range(1, h + 1)])
            )
            clv = np.where(single_buyer, purchases * population_value * discount_factor, clv)
        out[f"clv_{h}m"] = np.clip(clv, 0.0, None)
    return out


def _heuristic(summary: pd.DataFrame, horizons: tuple[int, ...], discount_rate: float) -> pd.DataFrame:
    """Defensible fallback: recency-weighted purchase rate times average order value."""
    out = summary.copy()
    t = out["T"].clip(lower=1.0)
    days_since_last = (out["T"] - out["recency"]).clip(lower=0.0)
    mean_gap = (out["T"] / (out["frequency"] + 1.0)).clip(lower=1.0)
    out["p_alive"] = 0.5 ** (days_since_last / mean_gap)
    daily_rate = (out["frequency"] + 1.0) / (out["T"] + 30.44)
    positive = out["monetary_value"][out["monetary_value"] > 0]
    fallback_value = float(positive.mean()) if len(positive) else 1.0
    avg = out["monetary_value"].where(out["monetary_value"] > 0, fallback_value)
    out["expected_avg_order"] = avg
    for h in horizons:
        purchases = daily_rate * out["p_alive"] * h * 30.44
        discount = float(
            np.mean([1.0 / (1.0 + discount_rate) ** (m / 12.0) for m in range(1, h + 1)])
        )
        out[f"purchases_{h}m"] = purchases.values
        out[f"clv_{h}m"] = (purchases * avg * discount).values
    return out


def predict_clv(
    summary: pd.DataFrame, horizons: tuple[int, ...], discount_rate: float
) -> tuple[pd.DataFrame, str, str]:
    if LIFETIMES_OK and len(summary) >= 30:
        try:
            return _probabilistic(summary, horizons, discount_rate), "BG/NBD + Gamma-Gamma", ""
        except Exception as exc:
            note = f"Fallback model used: the probabilistic fit failed ({type(exc).__name__})."
            return _heuristic(summary, horizons, discount_rate), "Heuristic (fallback)", note
    if LIFETIMES_OK:
        note = (
            f"Fallback model used: {len(summary):,} customers is too few for a stable "
            "probabilistic fit, so the heuristic is shown instead."
        )
    else:
        note = f"Fallback model used: the probabilistic library is unavailable ({LIFETIMES_ERR})."
    return _heuristic(summary, horizons, discount_rate), "Heuristic (fallback)", note


def build_customer_table(
    tx: pd.DataFrame, horizons: tuple[int, ...], discount_rate: float
) -> tuple[pd.DataFrame, str, str]:
    summary = build_summary(tx)
    predicted, method, note = predict_clv(summary, horizons, discount_rate)
    rfm = rfm_table(tx)
    cols = [
        "n_transactions",
        "avg_order_value",
        "total_revenue",
        "recency_days",
        "first_purchase",
        "last_purchase",
        "segment",
        "r_score",
        "f_score",
        "m_score",
    ]
    table = predicted.join(rfm[cols], how="inner")
    table.index.name = "customer_id"
    return table.reset_index(), method, note


# --------------------------------------------------------------------------- ui
def fmt_money(value: float, symbol: str) -> str:
    value = float(value)
    if abs(value) >= 1_000_000:
        text = f"{value / 1_000_000:,.2f}".rstrip("0").rstrip(".")
        return f"{symbol}{text}M"
    if abs(value) >= 1_000:
        text = f"{value / 1_000:,.1f}".rstrip("0").rstrip(".")
        return f"{symbol}{text}k"
    if 0 < abs(value) < 1:
        return f"{symbol}{value:.1f}"
    return f"{symbol}{value:,.0f}"


def inject_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;800&display=swap');
        html, body, [class*="css"], .stApp { font-family: 'Inter', ui-sans-serif, system-ui, sans-serif; }
        .stApp {
            background:
                radial-gradient(1100px 620px at 10% -12%, rgba(56,189,248,0.20), transparent 60%),
                radial-gradient(900px 520px at 92% -6%, rgba(167,139,250,0.18), transparent 58%),
                #070b16;
        }
        [data-testid="stSidebar"] { background: #0a1020; border-right: 1px solid rgba(148,163,184,0.14); }
        [data-testid="stSidebar"] label, [data-testid="stSidebar"] p, [data-testid="stSidebar"] h3 { color: #dbe4f3; }
        [data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"] { display: none; }
        .block-container { padding-top: 2.4rem; max-width: 1300px; }
        .app-title {
            font-size: 2.7rem; font-weight: 800; letter-spacing: -0.03em; line-height: 1.05;
            background: linear-gradient(92deg, #67e8f9 0%, #a78bfa 55%, #f0abfc 100%);
            -webkit-background-clip: text; background-clip: text; color: transparent;
        }
        .app-sub { color: #94a3b8; font-size: 1rem; margin: 0.25rem 0 1.4rem 0; }
        .metric-card {
            background: linear-gradient(160deg, rgba(30,41,59,0.92), rgba(12,18,34,0.92));
            border: 1px solid rgba(148,163,184,0.18); border-radius: 18px;
            padding: 18px 20px; box-shadow: 0 14px 34px rgba(2,6,23,0.55);
            min-height: 108px;
        }
        .metric-label { color: #94a3b8; font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.09em; font-weight: 600; }
        .metric-value { color: #f8fafc; font-size: 1.85rem; font-weight: 800; margin-top: 8px; letter-spacing: -0.02em; }
        .metric-sub { color: #67e8f9; font-size: 0.8rem; margin-top: 6px; }
        .section-title { font-size: 1.05rem; font-weight: 700; color: #e2e8f0; margin: 1.1rem 0 0.3rem 0; }
        .spot-card {
            background: linear-gradient(150deg, rgba(30,41,59,0.9), rgba(12,18,34,0.9));
            border: 1px solid rgba(148,163,184,0.18); border-radius: 18px; padding: 20px 22px;
            box-shadow: 0 14px 34px rgba(2,6,23,0.5);
        }
        .spot-name { font-size: 1.1rem; font-weight: 800; color: #f8fafc; margin-bottom: 10px; }
        .spot-line { color: #cbd5e1; font-size: 0.95rem; line-height: 1.55; margin-top: 6px; }
        .spot-line b { color: #67e8f9; }
        footer, #MainMenu { visibility: hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_card(label: str, value: str, sub: str) -> str:
    return (
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-sub">{sub}</div></div>'
    )


def style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#cbd5e1", size=12),
        margin=dict(l=10, r=14, t=48, b=10),
        height=height,
        title_font=dict(size=14, color="#e2e8f0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False, linecolor="rgba(148,163,184,0.2)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.12)", zeroline=False, linecolor="rgba(148,163,184,0.2)")
    return fig


@st.cache_data(show_spinner=False)
def cached_sample(n_customers: int, seed: int) -> pd.DataFrame:
    return generate_sample_transactions(n_customers, seed)


@st.cache_data(show_spinner=False)
def cached_table(tx: pd.DataFrame, horizons: tuple[int, ...], discount_rate: float):
    return build_customer_table(tx, horizons, discount_rate)


def main() -> None:
    st.set_page_config(page_title="CLV Predictor", page_icon=":bar_chart:", layout="wide")
    inject_css()

    st.markdown('<div class="app-title">CLV Predictor</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="app-sub">Customer lifetime value prediction &middot; BG/NBD + Gamma-Gamma '
        "with an RFM segment view</div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.markdown("### Data")
        source = st.radio("Data source", ["Sample dataset", "Upload CSV"], label_visibility="collapsed")
        tx = None
        if source == "Sample dataset":
            n_customers = st.slider("Customers to simulate", 300, 3000, 1200, step=100)
            seed = st.number_input("Random seed", 1, 9999, 7, step=1)
            tx = cached_sample(int(n_customers), int(seed))
            st.caption(
                f"{len(tx):,} transactions from {tx['customer_id'].nunique():,} customers "
                f"({tx['transaction_date'].min():%d %b %Y} to {tx['transaction_date'].max():%d %b %Y})"
            )
            st.download_button(
                "Download this sample as CSV",
                tx[["customer_id", "transaction_date", "amount"]].to_csv(index=False).encode("utf-8"),
                file_name="transactions_sample.csv",
                mime="text/csv",
            )
        else:
            uploaded = st.file_uploader("Transactions CSV", type=["csv"])
            st.caption(
                "Needs `customer_id`, `transaction_date` and `amount` columns. "
                "Switch to the sample dataset to download a file in the right format."
            )
            if uploaded is None:
                st.info("Upload a CSV to see the dashboard.")
                st.stop()
            try:
                tx, notes = load_transactions(uploaded)
            except Exception as exc:
                st.error(str(exc))
                st.stop()
            for n in notes:
                st.caption(n)
            st.caption(
                f"{len(tx):,} transactions from {tx['customer_id'].nunique():,} customers"
            )

        st.markdown("---")
        st.markdown("### Model controls")
        horizon = st.slider("Prediction horizon (months)", 3, 24, 12)
        top_n = st.slider("Customers in the top list", 5, 30, 12)
        discount_pct = st.slider("Annual discount rate (%)", 0, 30, 10)
        currency_label = st.selectbox("Currency", list(CURRENCY_SYMBOLS))
        symbol = CURRENCY_SYMBOLS[currency_label]
        st.markdown("---")
        st.caption("Built with Streamlit, lifetimes and Plotly.")

    discount = discount_pct / 100.0
    horizons = tuple(sorted({6, 12, int(horizon)}))
    with st.spinner("Fitting the model..."):
        table, method, note = cached_table(tx, horizons, float(discount))

    available_segments = [s for s in SEGMENT_ORDER if s in set(table["segment"])]
    with st.sidebar:
        picked = st.multiselect("Segments", available_segments, default=available_segments)

    view = table[table["segment"].isin(picked)] if picked else table
    if view.empty:
        st.warning("No customers left after the segment filter. Pick at least one segment.")
        st.stop()

    clv_col = f"clv_{int(horizon)}m"
    purch_col = f"purchases_{int(horizon)}m"
    total_clv = float(view[clv_col].sum())
    avg_clv = float(view[clv_col].mean())
    total_purch = float(view[purch_col].sum())
    top_slice = view.nlargest(max(1, int(round(len(view) * 0.1))), clv_col)
    top_share = float(top_slice[clv_col].sum() / total_clv) if total_clv else 0.0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(metric_card("Predicted CLV", fmt_money(total_clv, symbol), f"next {int(horizon)} months, {len(view):,} customers"), unsafe_allow_html=True)
    with c2:
        st.markdown(metric_card("Average per customer", fmt_money(avg_clv, symbol), f"median {fmt_money(view[clv_col].median(), symbol)}"), unsafe_allow_html=True)
    with c3:
        st.markdown(metric_card("Expected orders", f"{total_purch:,.0f}", f"{total_purch / max(len(view), 1):.2f} per customer"), unsafe_allow_html=True)
    with c4:
        st.markdown(metric_card("Top 10% share of CLV", f"{top_share * 100:.0f}%", f"{len(top_slice):,} customers carry it"), unsafe_allow_html=True)

    st.markdown('<div class="section-title">Who is worth the most, and who is drifting away</div>', unsafe_allow_html=True)
    left, right = st.columns(2)
    with left:
        positive = view[view[clv_col] >= 0.1].copy()
        if positive.empty:
            st.info("Every customer in this selection has a predicted CLV near zero over this horizon.")
        positive["_log_clv"] = np.log10(positive[clv_col].clip(lower=0.1))
        lo = int(np.floor(positive["_log_clv"].min())) if len(positive) else 0
        hi = int(np.ceil(positive["_log_clv"].max())) if len(positive) else 1
        fig = px.histogram(
            positive,
            x="_log_clv",
            nbins=max(12, (hi - lo) * 6),
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"segment": SEGMENT_ORDER},
            title=f"Predicted CLV distribution (next {int(horizon)} months)",
        )
        fig.update_layout(barmode="overlay", bargap=0.03, showlegend=False)
        ticks = list(range(lo, hi + 1))
        fig.update_xaxes(
            title=f"Predicted CLV ({symbol}, log scale)",
            tickmode="array",
            tickvals=ticks,
            ticktext=[fmt_money(10.0 ** t, symbol) for t in ticks],
            tickangle=0,
        )
        fig.update_yaxes(title="Customers")
        st.plotly_chart(style_fig(fig), width="stretch")
        tiny_count = int((view[clv_col] < 0.1).sum())
        if tiny_count:
            st.caption(
                f"{tiny_count:,} customers have a predicted CLV below {symbol}0.1 over this "
                "horizon and are not shown on the log scale."
            )

    with right:
        top = view.nlargest(top_n, clv_col).sort_values(clv_col)
        fig = px.bar(
            top,
            x=clv_col,
            y="customer_id",
            orientation="h",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"segment": SEGMENT_ORDER},
            title=f"Top {len(top)} customers by predicted CLV",
        )
        fig.update_traces(texttemplate="%{x:.3s}", textposition="outside", cliponaxis=False)
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title=f"Predicted CLV ({symbol})")
        fig.update_yaxes(title="")
        st.plotly_chart(style_fig(fig), width="stretch")

    left, right = st.columns(2)
    with left:
        fig = px.scatter(
            view,
            x="n_transactions",
            y="avg_order_value",
            size=clv_col,
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"segment": SEGMENT_ORDER},
            hover_name="customer_id",
            size_max=26,
            opacity=0.8,
            title="Frequency vs average order value (bubble size = CLV)",
        )
        fig.update_xaxes(title="Purchases so far", type="log", dtick=1)
        fig.update_yaxes(title=f"Average order value ({symbol})", type="log", dtick=1)
        st.plotly_chart(
            style_fig(fig, height=430).update_layout(
                legend=dict(orientation="h", yanchor="top", y=-0.18, x=0, title=""),
                margin=dict(b=80),
            ),
            width="stretch",
        )

    with right:
        monthly = (
            tx.set_index("transaction_date")["amount"].resample("ME").sum().reset_index()
        )
        fig = go.Figure(
            go.Scatter(
                x=monthly["transaction_date"],
                y=monthly["amount"],
                mode="lines",
                line=dict(color="#67e8f9", width=2.5, shape="spline"),
                fill="tozeroy",
                fillcolor="rgba(103,232,249,0.14)",
                hovertemplate="%{x|%b %Y}<br>" + symbol + "%{y:,.0f}<extra></extra>",
            )
        )
        fig.update_layout(title="Revenue over time (monthly)")
        fig.update_yaxes(title=f"Revenue ({symbol})")
        st.plotly_chart(style_fig(fig, height=420), width="stretch")

    left, right = st.columns(2)
    with left:
        seg = (
            view.groupby("segment")
            .agg(customers=("customer_id", "count"), avg_clv=(clv_col, "mean"), total_clv=(clv_col, "sum"))
            .reindex([s for s in SEGMENT_ORDER if s in set(view["segment"])])
            .reset_index()
        )
        fig = px.bar(
            seg,
            x="segment",
            y="avg_clv",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            text="customers",
            title="Average CLV by segment",
        )
        fig.update_traces(
            texttemplate="%{text}", textposition="outside", cliponaxis=False, textfont_size=11
        )
        fig.update_layout(showlegend=False)
        fig.update_xaxes(title="")
        fig.update_yaxes(title=f"Average CLV ({symbol})")
        st.plotly_chart(style_fig(fig), width="stretch")
        st.caption("The number above each bar is how many customers are in that segment.")

    with right:
        st.markdown('<div class="section-title">Customer spotlight</div>', unsafe_allow_html=True)
        spot = st.selectbox(
            "Pick a customer",
            view.nlargest(60, clv_col)["customer_id"].tolist(),
            label_visibility="collapsed",
        )
        row = view[view["customer_id"] == spot].iloc[0]
        months = int(horizon)
        per_month = float(row[clv_col]) / max(months, 1)
        st.markdown(
            f'<div class="spot-card">'
            f'<div class="spot-name">{spot} &middot; {row["segment"]}</div>'
            f'<div class="spot-line">Expected to place about <b>{row[purch_col]:.1f} more orders</b> '
            f"over the next {months} months, worth roughly <b>{fmt_money(row[clv_col], symbol)}</b> "
            f"in total, about {fmt_money(per_month, symbol)} a month.</div>"
            f'<div class="spot-line">Still active: <b>{row["p_alive"] * 100:.0f}%</b> likely &middot; '
            f"average order {fmt_money(row['expected_avg_order'], symbol)} &middot; "
            f'{int(row["n_transactions"])} orders so far &middot; last order '
            f'{pd.Timestamp(row["last_purchase"]).strftime("%d %b %Y")}.</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.caption(f"Model: {method}. {note}" if note else f"Model: {method}.")

    with st.expander("Customer-level table and method"):
        show_cols = [
            "customer_id",
            "segment",
            clv_col,
            purch_col,
            "p_alive",
            "expected_avg_order",
            "n_transactions",
            "avg_order_value",
            "total_revenue",
            "recency_days",
        ]
        display = view[show_cols].copy()
        display.columns = [
            "Customer",
            "Segment",
            f"CLV {int(horizon)}m",
            f"Orders {int(horizon)}m",
            "P(active)",
            "Expected order value",
            "Orders so far",
            "Avg order value",
            "Revenue so far",
            "Days since last order",
        ]
        display["P(active)"] = display["P(active)"].map(lambda v: f"{v * 100:.0f}%")
        display[f"CLV {int(horizon)}m"] = display[f"CLV {int(horizon)}m"].round(0)
        display[f"Orders {int(horizon)}m"] = display[f"Orders {int(horizon)}m"].round(2)
        display["Expected order value"] = display["Expected order value"].round(0)
        display["Avg order value"] = display["Avg order value"].round(0)
        display["Revenue so far"] = display["Revenue so far"].round(0)
        display["Days since last order"] = display["Days since last order"].astype(int)
        st.dataframe(display.sort_values(f"CLV {int(horizon)}m", ascending=False), width="stretch", height=320)
        st.download_button(
            "Download customer-level scores (CSV)",
            view.to_csv(index=False).encode("utf-8"),
            file_name="clv_scores.csv",
            mime="text/csv",
        )
        st.markdown(
            """
**How the numbers are made**

* Purchase frequency is modelled with **BG/NBD** (Beta Geometric / Negative Binomial
  Distribution): each customer has a purchase rate and a dropout probability, estimated
  from their own order history.
* Monetary value is modelled with **Gamma-Gamma**, which estimates a customer's average
  order value from their repeat purchases.
* **CLV** is the expected number of purchases over the horizon times the expected order
  value, discounted monthly at the rate you set. "P(active)" is the probability the
  customer is still alive (not churned) today.
* The **RFM segments** are separate from the CLV model: recency, frequency and monetary
  value are scored in quintiles and mapped to named segments so the list can be acted on.
* If `lifetimes` cannot be imported or the fit fails, the app falls back to a
  recency-weighted heuristic (purchase rate x survival proxy x average order value) and
  says so under the spotlight card.
            """
        )


if __name__ == "__main__":
    main()
