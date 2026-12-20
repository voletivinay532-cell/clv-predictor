# CLV Predictor

Predict how much revenue each customer will generate over the next 6 to 12 months from nothing but a transaction log, and explore it in an interactive dashboard.

**Live demo:** https://clv-predictor-vinay.streamlit.app/ - the dashboard runs on Streamlit Community Cloud with the sample data already loaded.

[![tests](https://github.com/voletivinay532-cell/clv-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/voletivinay532-cell/clv-predictor/actions/workflows/tests.yml)

```bash
pip install -r requirements.txt && streamlit run app.py
```

![The dashboard in action](docs/demo%20(2).gif)

## Results

Two datasets: the real UCI Online Retail log, and the simulated sample the app ships with. Same protocol on both: fit on everything before a cutoff, then score the last 90 days, which the model never saw.

### Real data: UCI Online Retail

541,909 transaction lines from a UK online gift retailer, December 2010 to December 2011. Cleaned to **237,177 transactions and 4,338 customers** with `python load_online_retail.py`. Holdout: 21 Sep to 9 Dec 2011.

| Method | MAE (GBP) | Rank correlation | Predicted / actual spend | Top-decile lift |
| --- | --- | --- | --- | --- |
| **BG/NBD + Gamma-Gamma (this app)** | **473** | **0.50** | 0.56 | **5.2x** |
| Gradient boosting (RFM features) | 535 | 0.42 | **0.78** | 5.1x |
| Previous 90 days, repeated | 498 | 0.44 | 0.62 | 5.1x |
| Historical mean per customer | 666 | n/a | 0.60 | 1.0x |
| Predict zero | 628 | n/a | 0.00 | 1.0x |

Honest read: the holdout window is the run-up to Christmas, when this retailer's spend runs well above its baseline, and the model has no seasonality term, so it under-predicts the total by about 44% (ratio 0.56). The ranking still holds: the top decile by predicted CLV generated 5.2x the average customer's spend. The boosted model is the best calibrated on the total (0.78) because it leans on recent spend and picks up the seasonal level, but it ranks worse than the probabilistic model (0.42 against 0.50).

Snapshot on this data: median 12-month CLV **GBP 429**, mean GBP 1,112, top 10% of customers = **61%** of predicted CLV, Champions = 61%.

### Sample data (simulated, ships with the app)

1,058 customers, 9,912 transactions, two years. Holdout: the last 90 days.

| Method | MAE (Rs) | Rank correlation | Predicted / actual spend | Top-decile lift |
| --- | --- | --- | --- | --- |
| **BG/NBD + Gamma-Gamma (this app)** | **1,072** | 0.69 | 1.13 | **4.8x** |
| Gradient boosting (RFM features) | 1,114 | 0.63 | **1.01** | 4.4x |
| Previous 90 days, repeated | 1,112 | **0.72** | 1.15 | 4.4x |
| Historical mean per customer | 1,628 | n/a | 0.81 | 0.8x |
| Predict zero | 1,310 | n/a | 0.00 | 0.8x |

Snapshot: median 12-month CLV Rs 994, mean Rs 2,715, top 10% of customers = 51% of predicted CLV, Champions = 66%. Purchase counts calibrate too: 1,563 predicted against 1,427 actual (1.10x).

### Which model wins, and why

BG/NBD + Gamma-Gamma has the lowest error and the strongest top decile on both datasets. It is also the only one of the two that produces a probability a customer is still active, which is what the segment view runs on. Gradient boosting is the better forecaster of the *total* when the future resembles the recent past: on the real data it landed at 0.78 of actual against 0.56 for the probabilistic model, because recent spend carries the seasonal level. What it cannot do is separate a lapsed big spender from an active one, so it ranks worse on both datasets. Neither wins outright: use the probabilistic model for ranking and for anything you have to explain, and the boosted model if you need the size of the total and your data has seasonality.

`python evaluation.py` reproduces every number above. Add `--csv data/online_retail_transactions.csv` for the real-data table. Results are written to `evaluation_results.json`.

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

If `lifetimes` is unavailable or the fit fails, the app falls back to a recency-weighted heuristic and says so on screen; on messy real logs it retries with stronger regularisation before giving up. One-time buyers are scored with the fitted mean order value, because Gamma-Gamma has no repeat history to extrapolate from for them.

## Real data: UCI Online Retail

The loader downloads the public dataset, cleans it into the app's schema and writes a CSV the app and the evaluation both accept:

```bash
python load_online_retail.py
# downloads https://archive.ics.uci.edu/static/public/352/online+retail.zip (~24 MB)
# writes data/online_retail_transactions.csv  (237,177 rows, 4,338 customers)

python evaluation.py --csv data/online_retail_transactions.csv
```

Dropped, and why: 135,080 lines with no customer ID (they cannot be attributed to a customer), 8,905 cancelled invoices, 40 non-positive prices, plus exact duplicates. Amount is quantity times unit price per line.

If the download is blocked on your network, download the zip yourself from
<https://archive.ics.uci.edu/dataset/352/online+retail> and pass it in:
`python load_online_retail.py --zip path/to/online+retail.zip`. To see it in the dashboard, upload `data/online_retail_transactions.csv` with the sidebar's **Upload CSV**.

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

## Run it with Docker

```bash
docker build -t clv-predictor .
docker run -p 8501:8501 clv-predictor
```

Then open http://localhost:8501. The image is `python:3.11-slim` plus the pinned requirements, runs Streamlit on port 8501, and exposes a container health check on `/_stcore/health`.

## Exploration notebook

`notebooks/exploration.ipynb` is the exploration behind the model: customer counts, the share of one-time buyers, how heavy-tailed spend is, revenue over time, and what each of those implies for the choice of model. It runs on the built-in sample data, so it works from a fresh clone.

```bash
pip install jupyter && jupyter notebook notebooks/exploration.ipynb
```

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

22 tests cover the sample generator, model fitting and prediction shapes, the CSV cleaning path, the segment rules, the UCI loader's cleaning, the gradient-boosted model path and the holdout evaluation. They run on every push to `main` in GitHub Actions.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (it is already at https://github.com/voletivinay532-cell/clv-predictor).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Choose **New app**, pick the `clv-predictor` repository, branch `main`, main file path `app.py`, then **Deploy**.
4. The first build takes a couple of minutes. Streamlit gives you a public app URL and redeploys automatically on every push to `main`.

## Limits worth knowing

- No seasonality term. On the real data the model under-predicted the pre-Christmas window by 44%; a seasonal baseline or month-of-year features would fix that.
- The bundled dataset is simulated. On real data, quality depends on history length: a year or more of transactions per customer gives the model something to work with.
- Customers with a single purchase get a wide uncertainty band in reality; this app shows a point estimate, not a confidence interval.
- CLV here forecasts spend, not profit. It does not know your margins or your costs to serve.
- BG/NBD assumes purchases are independent of each other. Fixed billing cycles and contract renewals need a different model.
- The "previous 90 days repeated" baseline is competitive on ranking; if your only need is ordering customers, that baseline plus a spreadsheet may be enough.

## License

MIT, see [LICENSE](LICENSE).
