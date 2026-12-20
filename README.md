# CLV Predictor

Customer lifetime value prediction from a transaction log, with an interactive dashboard.

CLV Predictor takes a table of past purchases and estimates how much revenue each
customer is likely to generate over the next few months, so you can see who is worth
keeping, who is drifting away, and where the next rupee of retention spend should go.

## What it does

- Generates a two-year sample transaction dataset on first run, so the app works with
  no setup and no data of your own.
- Accepts your own CSV (`customer_id`, `transaction_date`, `amount`).
- Fits a probabilistic CLV model: **BG/NBD** for how often a customer will buy and
  whether they are still active, **Gamma-Gamma** for how much they spend per order.
- Adds an **RFM segment view** (recency, frequency, monetary value) so the list can be
  acted on, not just scored.
- Shows plain-language output per customer: expected purchases, expected spend and CLV
  over the next 6 and 12 months, plus the probability the customer is still active.

## The method

| Step | What happens |
| --- | --- |
| Summary | Each customer is reduced to frequency (repeat purchases), recency, observation age (T) and average order value. |
| Frequency | BG/NBD models a purchase rate and a dropout probability per customer, so dormant customers are not scored like active ones. |
| Value | Gamma-Gamma models average order value from repeat purchases. One-time buyers are scored with the fitted mean order value, because Gamma-Gamma has no history to extrapolate from for them. |
| CLV | Expected purchases over the horizon x expected order value, discounted monthly at the rate set in the sidebar. |
| Segments | R, F and M are scored in quintiles and mapped to Champions, Loyal, New / Promising, Needs Attention, At Risk, Can't Lose and Hibernating. |

If `lifetimes` cannot be imported, or the fit fails on your data, the app falls back to a
recency-weighted heuristic (purchase rate x survival proxy x average order value) and says
so under the customer spotlight card.

## What the dashboard shows

- Four headline metrics: predicted CLV for the selected base, average and median CLV,
  expected orders, and the share of CLV carried by the top 10% of customers.
- Predicted CLV distribution, coloured by segment.
- Top N customers by predicted CLV.
- Frequency vs average order value scatter, with bubble size showing CLV.
- Monthly revenue over the history in the data.
- Average CLV by segment, and a customer spotlight that translates one customer's
  numbers into a sentence.
- A full customer-level table with CSV download.

Sidebar controls: sample size and seed (or CSV upload), prediction horizon in months,
number of customers in the top list, annual discount rate, segment filter and currency.

## Run it locally

```bash
git clone https://github.com/voletivinay532-cell/clv-predictor.git
cd clv-predictor
pip install -r requirements.txt
streamlit run app.py
```

It opens at http://localhost:8501. Nothing else is needed: the sample dataset is built in.

## Use your own data

Switch the sidebar to **Upload CSV**. The file needs one row per transaction:

```csv
customer_id,transaction_date,amount
CUST-0001,2026-01-04,749.00
CUST-0001,2026-02-11,320.50
```

Column names are matched case-insensitively, and `customer`, `cust_id`, `date`,
`order_date`, `invoice_date`, `revenue`, `value`, `total` and `sales` are accepted as
aliases. Rows with unreadable dates or non-positive amounts are dropped and the app tells
you how many. Switch the sidebar back to the sample dataset and use **Download this sample
as CSV** to get a file in exactly the right format.

## Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (it already is, at
   https://github.com/voletivinay532-cell/clv-predictor).
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Choose **New app**, pick the `clv-predictor` repository, branch `main`, main file
   path `app.py`, then **Deploy**.
4. The first build takes a couple of minutes. Streamlit gives you a public app URL, and
   redeploys automatically whenever you push to `main`.

## Limits worth knowing

- The bundled dataset is simulated. On real data, quality depends on history length: a
  year or more of transactions per customer gives the model something to work with.
- Customers with a single purchase get a wide uncertainty band in reality; this app shows
  a point estimate, not a confidence interval.
- CLV here is a forecast of spend, not profit: it does not know your margins or costs.
- BG/NBD assumes purchases happen independently of each other. Subscription businesses
  with fixed billing cycles need a different model.
