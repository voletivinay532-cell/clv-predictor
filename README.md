# CLV Predictor

Predict how much revenue each customer will generate over the next 6 to 12 months from nothing but a transaction log, and explore it in an interactive dashboard.

[![tests](https://github.com/voletivinay532-cell/clv-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/voletivinay532-cell/clv-predictor/actions/workflows/tests.yml)

```bash
pip install -r requirements.txt && streamlit run app.py
```

![The dashboard in action](docs/demo.gif)

## Results

The model is fitted on everything before a cutoff and then scored on the last 90 days, which it never saw. Same customers, same window, four methods:

| Method | MAE (Rs) | Rank correlation | Predicted / actual spend | Top-decile lift |
| --- | --- | --- | --- | --- |
| **BG/NBD + Gamma-Gamma (this app)** | **1,072** | 0.69 | **1.13** | **4.8x** |
| Previous 90 days, repeated | 1,112 | **0.72** | 1.15 | 4.4x |
| Historical mean per customer | 1,628 | n/a | 0.81 | 0.8x |
| Predict zero | 1,310 | n/a | 0.00 | 0.8x |

Read that honestly: the model has the lowest error, the best-calibrated total and the strongest top decile (the top 10% of customers by predicted CLV produced 4.8x the average customer's spend, 41% of all holdout spend). The simple "repeat the last 90 days" baseline ranks customers slightly better on rank correlation (0.72 vs 0.69) and is only 4% worse on MAE, so this is a real baseline, not a straw man. The model still wins where it matters for a budget decision: the size of the total and who lands in the top decile.

Purchase counts calibrate too: 1,563 predicted against 1,427 actual over the holdout (1.10x), and the ten predicted deciles track actual counts from 0 to 607.

On the current snapshot (1,058 customers, 9,912 transactions):

| Metric | Value |
| --- | --- |
| Median 12-month CLV | Rs 994 |
| Mean 12-month CLV | Rs 2,715 |
| Top 10% share of predicted CLV | 51% |
| Champions share of predicted CLV | 66% |

The sample data is simulated, so these numbers show the pipeline works end to end rather than benchmark anyone's business. `python evaluation.py` reproduces every number above and writes `evaluation_results.json`.

## Who this is for

A retention or CRM team has a fixed budget for discounts, win-back emails and account-manager time. The real question that budget asks is which customers are worth spending on next quarter, and which high-value customers have quietly stopped buying. A CLV ranking turns a flat customer list into a priority order, and the RFM segments give the reason to act: a Champion gets a loyalty offer, an At-Risk customer gets a win-back, a Hibernating one gets nothing. It forecasts spend, not profit, so put your margins in before you commit real money against it.

## How it works, in plain English

Two things decide what a customer is worth: how often they buy, and whether they are still around. **BG/NBD** assumes each customer buys at their own steady rate and can silently drop out at any moment. From the pattern of past purchases it estimates both, so someone who bought ten times last year and nothing for six months is treated very differently from someone who bought once last week. **Gamma-Gamma** does the same job for order size: each customer has their own average order value, and individual orders are noisy draws around it, so one big purchase does not make someone a whale. Multiply expected orders by expected order value, discount the result back to today, and you have a CLV. The assumption that makes this work is that purchases are independent events driven by a stable personal rate, which fits retail, grocery, e-commerce and most consumer subscription data, and fits contract billing badly.

## What the dashboard shows

- Four headline metrics: predicted CLV for the selected base, average and median CLV, expected orders, and the share of CLV carried by the top 10%.
- Predicted CLV distribution, on a log scale, coloured by segment.
- The top N customers by predicted CLV.
- Frequency vs average order value, with bubble size showing CLV.
- Monthly revenue across the history in the data.
- Average CLV by segment, plus a customer spotlight that turns one customer's numbers into a sentence.
- A customer-level table with CSV download.

Sidebar controls: sample size and seed (or CSV upload), prediction horizon in months, number of customers in the top list, annual discount rate, segment filter and currency.

If `lifetimes` is unavailable or the fit fails, the app falls back to a recency-weighted heuristic and says so on screen. One-time buyers are scored with the fitted mean order value, because Gamma-Gamma has no repeat history to extrapolate from for them.

## Screenshots

![Dashboard](docs/dashboard.png)

![Customer table and method notes](docs/customer-table.png)

## Run it locally

```bash
git clone https://github.com/voletivinay532-cell/clv-predictor.git
cd clv-predictor
pip install -r requirements.txt
streamlit run app.py
```

It opens at http://localhost:8501. Nothing else is needed: the two-year sample dataset is built in.

## Use your own data

Switch the sidebar to **Upload CSV**. One row per transaction:

```csv
customer_id,transaction_date,amount
CUST-0001,2026-01-04,749.00
CUST-0001,2026-02-11,320.50
```

Column names are matched case-insensitively, and `customer`, `cust_id`, `date`, `order_date`, `invoice_date`, `revenue`, `value`, `total` and `sales` are accepted as aliases. Rows with unreadable dates or non-positive amounts are dropped and the app tells you how many. Switch the sidebar back to the sample dataset and use **Download this sample as CSV** for a file in exactly the right format.

## Tests

```bash
pip install pytest && python -m pytest -q
```

17 tests cover the sample generator, model fitting and prediction shapes, the CSV cleaning path, the segment rules and the holdout evaluation. They run on every push to `main` in GitHub Actions.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (it is already at https://github.com/voletivinay532-cell/clv-predictor).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Choose **New app**, pick the `clv-predictor` repository, branch `main`, main file path `app.py`, then **Deploy**.
4. The first build takes a couple of minutes. Streamlit gives you a public app URL and redeploys automatically on every push to `main`.

## Limits worth knowing

- The bundled dataset is simulated. On real data, quality depends on history length: a year or more of transactions per customer gives the model something to work with.
- Customers with a single purchase get a wide uncertainty band in reality; this app shows a point estimate, not a confidence interval.
- CLV here forecasts spend, not profit. It does not know your margins or your costs to serve.
- BG/NBD assumes purchases are independent of each other. Fixed billing cycles and contract renewals need a different model.
- The "previous 90 days repeated" baseline is competitive on ranking; if your only need is ordering customers, that baseline plus a spreadsheet may be enough.

## License

MIT, see [LICENSE](LICENSE).
