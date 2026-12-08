# J&J Market Express: Click-and-Collect Operations Analytics

A business analytics assignment. **J&J Market Express** is a fictional grocery chain with five stores offering click-and-collect orders, picked up at the curb or by a courier. Working from the company's DuckDB database (40,000+ orders, plus customers, stores, staffing, weather and reviews), the project covers four stages:
1. **Explore and clean** the data with SQL.
2. **Build a live dashboard** for a store having a bad night.
3. **Predict which open orders will fail** while there's still time to act.
4. **Classify customer complaints** with a fine-tuned language model.

**Author:** Romaisa Nadeem

**Tools:** DuckDB (SQL) · pandas · Plotly · scikit-learn · PyTorch · Hugging Face Transformers

![Elmsford backlog](images/elmsford_backlog.png)

## Key findings

### Part 1: Explore the data (SQL)

![On-time rate by hour](images/on_time_by_hour.png)

**85.1% of orders are ready on time.** Performance is weakest:
- for courier orders (79.5% vs. 88.6% curbside),
- at Harbourview (83.0%) and Elmsford (83.9%),
- in the lunch hours and the evening rush (59% for orders placed at 8pm).

**An inner join silently drops 361 orders.** A left anti-join with bracketed keys (`'[' || store_id || ']'`) showed why:
- 321 orders have lower-case store codes with trailing spaces. These are real orders, so the codes were fixed.
- 40 are test orders: store code `TST`, IDs starting with `TX`. These were removed.

Further checks found:
- 120 exact duplicate orders,
- 45 orders whose timestamps are in an impossible order (for example, ready before picking started),
- 15 orders cancelled *after* pickup, which were kept as picked up.

The clean view keeps 40,167 orders, and every one survives the join.

### Part 2: Elmsford at 7:00pm on a bad Saturday

Using only data stamped at or before 7:00pm (no peeking at later events):
- **Waits doubled.** The median wait was 29 minutes vs. about 15 on the previous four Saturdays. Every order shifted up, not just a few outliers.
- **The cause was staffing, not demand.** Only 3 pickers were scheduled from 2–4pm, while orders ran above normal (7.3 orders per picker vs. about 4.6). The backlog grew from about 8 to 27 open orders and never cleared (chart above).
- **At 7pm:** 3 orders were already late, 3 courier orders were due within 10 minutes and unstarted, and 21 of the 27 open orders had not been started.

The notebook ends Part 2 with a short, jargon-free **memo to the shift lead** listing four actions for the next 30 minutes.

### Part 3: Predicting failures while orders are in progress

![Failure model by minute](images/failure_model_by_minute.png)

Each training row is **one open order at one 5-minute check**, using only what is known at that moment: time left, whether picking has started, how many orders are open at the store, and pickers on shift. That's 183,513 snapshots from 40,167 orders. The data is split **by time**: train on 7 Sep–18 Oct, test on 19 Oct–1 Nov. A random split would leak checks of the same order and the same busy afternoon into both sets.

| Model | ROC AUC | Accuracy |
|---|---|---|
| Baseline (past fail rate at the same minute) | 0.66 | 0.77 |
| Logistic regression | 0.91 | 0.87 |
| **Random forest** | **0.93** | **0.87** |

- **Best time to act: 5–10 minutes after placement.** Prediction peaks there (AUC 0.93), with 25–40 minutes still left before the promised time.
- **Worked example:** an Elmsford order 20 minutes in, with 15 minutes left, picking not started and 8 open orders for 3 pickers, gets P(fail) = 0.71. It did fail.
- **Time until pickup:** a second random forest predicts time until pickup within 4.9 minutes on average, vs. 6.9 for the rule *promised time − now*, and without that rule's 5.8-minute bias.

### Part 4: Listen to customers

- **Fine-tuned DistilBERT** classifies complaint reasons in 1,442 coded reviews with **macro-F1 0.84** (accuracy 0.90) on held-out reviews. Most errors are sarcasm ("Room temperature ice cream, how innovative."), mixed reviews, or reviews the care team had mislabelled.
- **An off-the-shelf sentiment model** can only say POSITIVE or NEGATIVE. It can't tell the manager *why* customers are unhappy, and it called 45 of 172 happy reviews NEGATIVE.
- **Stores:** after the 601 uncoded reviews are classified, the stores with the most wait-time complaints (Elmsford, Millbrook, Harbourview) are also the ones with the most late orders.
- **Leakage check:** every review was written *after* its order ended, so an order's own review can't be used to predict that order.

## Repository structure

```
├── jj_market_express_analytics.ipynb   # full analysis, with outputs
├── data/
│   └── jj_market_express.duckdb        # orders, customers, stores, staffing, weather, reviews
├── images/                             # README charts
├── requirements.txt
└── README.md
```

## How to run

```bash
git clone https://github.com/<your-username>/jj-market-express-analytics.git
cd jj-market-express-analytics
pip install -r requirements.txt
jupyter notebook jj_market_express_analytics.ipynb
```

- **Database version:** the file needs **DuckDB 2.0 or newer**.
- **Run time:** Parts 1–3 take under a minute.
- **Part 4:** fine-tuning DistilBERT downloads models from Hugging Face and takes a few minutes on a laptop CPU. The Part 4 outputs saved in the notebook are from the original run.
- **The database file changes when you run it:** the notebook adds its views and snapshot table to it.

## Data

A synthetic dataset created for a graduate business analytics course. J&J Market Express, its stores and its customers are fictional.
