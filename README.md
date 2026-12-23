# Mortgage Loan Analytics

A data-science capstone I did in late 2020: four years of mortgage applications from a New York / New Jersey mortgage bank, put next to interest rates and housing data to answer the questions a bank's operations team actually asks. How many loans should we expect next month? Where does the business come from? What moves the numbers?

![Monthly loan applications, Oct 2014 to Dec 2018](figures/output_19_1.png)

## The question

A mortgage bank has to staff loan officers, processors and underwriters ahead of demand, but demand swings a lot from month to month (19 to 78 applications in this data). I wanted to know:

1. **What does the business look like?** Volume, seasonality, loan mix, where the loans are.
2. **What drives it?** Mainly the 10-year Treasury rate, which mortgage rates follow, plus housing supply.
3. **Can we forecast it?** Applications and loan volume per month, quarter and year.
4. **Can a model predict a loan's characteristics?** Loan type, fixed vs adjustable rate, and loan amount, from everything else in the application.

## The data

| Source | What it is |
|---|---|
| Loan applications | 2,501 applications, Oct 2014 to Dec 2018, 24 columns: amount, home value, CLTV, FICO, loan type and purpose, unit type, city, state, ZIP, lender, loan officer, date |
| `data/US10Y.csv`, `data/DGS10.csv` | 10-year Treasury yield, monthly and daily (FRED) |
| `data/MonHouseSupply.csv`, `data/HouseSoldNew1F.csv` | Monthly housing supply and new one-family homes sold (FRED) |
| `data/sp500.csv` | S&P 500, for comparison |

**The loan file in this repo is synthetic.** The original was a real export, with borrower names masked but city, ZIP, amount and credit score on every row, so it isn't published. `data/mwb_synthetic.csv` has the same columns and roughly the same make-up (state, loan type and lender shares, amount distributions per property type, about 49 loans a month), and `scripts/make_synthetic_data.py` regenerates it. Every number and chart in this README comes from the original data.

## How I went about it

```mermaid
flowchart LR
    A[Loan applications<br/>2,501 rows] --> C[Clean and encode<br/>label + one-hot, forward fill]
    B[FRED series<br/>10Y rate, housing supply] --> D
    C --> D[Monthly table<br/>joined on date]
    D --> E[Explore<br/>volume, seasonality,<br/>geography, loan mix]
    D --> F[Statistics<br/>correlation + bootstrap CI,<br/>ADF random-walk test,<br/>autocorrelation]
    D --> G[Forecast<br/>AR model, monthly /<br/>quarterly / annual]
    C --> H[Models<br/>regression and<br/>classification]
    E & F & G & H --> R[Reports + slides]
```

## What I found

**The business.** $1.11 billion of loans over 51 months, a median loan of $400k and a median FICO of 732.
- **Geography:** 72% New York and 27% New Jersey. Brooklyn alone is about one loan in six. The bank was also licensed in CT, PA and FL, but those states barely show up.
- **Loan mix:** 69% conventional, 17% FHA. 68% are purchases rather than refinances.
- **Rate type:** 90% fixed-rate.
- **Property type:** mostly one- and two-family homes.

![Quarterly loan volume](figures/output_96_1.png)

**Volume is steady year to year and lumpy month to month.** Each full year came in at $257–269M. Quarters swing between about $54M and $77M, with the second quarter usually the strongest. Monthly loan count and monthly volume move together closely (Pearson r = 0.83), so forecasting the count gets you most of the way to forecasting the money.

**Interest rates.** An augmented Dickey-Fuller test can't reject a random walk for the monthly 10-year rate (p > 0.05). The bank's monthly volume, though, is stationary (p < 0.05): it moves around a stable level rather than drifting. Rate changes have almost no autocorrelation day to day (0.07) but noticeably negative autocorrelation year to year (−0.22). A year of rising rates tends to be followed by falling ones, which fits how the economy reacts to rates.

## Forecasting

I fitted an autoregressive model, AR(1) (written as ARMA(1,0) in the notebook), to monthly applications, monthly volume, and quarterly and annual volume.

![Monthly application forecast](figures/output_160_0.png)

The honest reading of this chart: the forecast is a flat line at the average, **about 49 applications a month, with a 95% interval of roughly 26 to 72**. Monthly volume comes out at about $22M ($13–32M) and quarterly at about $67M ($52–80M). There's little month-to-month memory in the series, so the model falls back to the mean. That's still useful for staffing, because it says how wide a range to plan for. But it isn't a model that spots a busy month coming.

## Models

I tried the usual line-up from scikit-learn. The column that matters is the last one: the score you'd get by always guessing the most common answer.

| Target | Model | Result | Always guessing the majority |
|---|---|---|---|
| Loan type (conventional, FHA, …) | Logistic regression | 69–70% accuracy | 69% (conventional) |
| Loan type | Random forest | 77–78% | 69% |
| Fixed vs adjustable rate | Random forest | 91% | 90% (fixed) |
| Fixed vs adjustable rate | SVM | 90% | 90% |
| Fixed vs adjustable rate | k-nearest neighbours | 89% | 90% |
| Fixed vs adjustable rate | Decision tree | 84% | 90% |
| Loan amount | Linear, ridge, lasso, elastic net, SGD | R² ≈ 0.12 | 0 |
| Loan amount | Support vector regression | R² < 0 | 0 |

What this says:
- **The random forest learned something real about loan type**: 77–78% against a 69% baseline.
- **Fixed vs adjustable rate is close to unpredictable from the rest of the application.** Every model scores at or below always answering "fixed", so the 84–91% figures look good but aren't.
- **Loan amount is mostly not explained by the other fields** (R² of 0.12). The size of a loan depends on the property and the buyer far more than on anything in this table.

The notebook also has a section where KNN and logistic regression jump from 36% to 93% accuracy after scaling. **That section runs on synthetic points from `make_blobs`, not on the loan data.** It's a demonstration of why feature scaling matters, and those numbers don't describe this project.

## What I'd do differently now

- **Check baselines before quoting accuracy.** The table above is what I wish the original report had led with.
- **Use stratified splits and better metrics.** The class imbalance (90/10 for fixed vs ARM) needs a stratified split and precision/recall or ROC-AUC, not plain accuracy.
- **Forecast with the drivers.** A model with the rate as an input (ARIMAX, or gradient boosting on lagged features) is the real test of whether rates predict demand.
- **Keep the notebook runnable.** It uses `sklearn.cross_validation` and `statsmodels.tsa.arima_model`, both removed since, and reads from `c:/scripts/`. It's kept here as it was submitted, outputs included.

## Repository

```
mortgage_loan_analytics.ipynb   the full analysis (271 cells), as submitted in 2020
reports/                        milestone report, EDA and statistics report, in-depth analysis,
                                final report, and the presentation (PDF and PowerPoint)
figures/                        every chart exported from the notebook
data/                           FRED series, S&P 500, and the synthetic loan file
scripts/make_synthetic_data.py  regenerates data/mwb_synthetic.csv (python 3, no dependencies)
```

To regenerate the synthetic data, or check it's in sync (CI does this on every push):

```bash
python scripts/make_synthetic_data.py
python scripts/make_synthetic_data.py --check
```

## Tools

Python, pandas, NumPy, SciPy, statsmodels, scikit-learn, matplotlib and seaborn, in Jupyter.
