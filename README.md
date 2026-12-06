# econ3916-final
# Predicting Home Sale Prices in Ames, Iowa

**ECON 3916 Final Project — ML Prediction Project**

| | |
|---|---|
| 📊 **Live dashboard** | [shanshiny06-econ3916-final-app-399xpd.streamlit.app](https://shanshiny06-econ3916-final-app-399xpd.streamlit.app/) |
| 🎥 **3-minute video** | [youtu.be/fhMdSTjbznQ](https://youtu.be/fhMdSTjbznQ) |

## Video

[Watch the 3-minute brief](https://youtu.be/fhMdSTjbznQ)

## Q&A

Questions and answers are in the [Issues tab](../../issues).

## The question

**How well can we predict the sale price of a home in Ames, Iowa from its characteristics, and is that accurate enough to act on?**

This is a *prediction* project, not a causal one. The model tells you what a home is likely to sell for; it does **not** tell you how much any single feature (for example, adding a garage) *causes* the price to change.

**Stakeholder:** a local property tax assessor's office, which has to estimate market values for thousands of homes every year.

## Headline result

| Model | CV RMSE (log price) | Test RMSE (log price) | 95% CI (bootstrap) |
|---|---|---|---|
| Baseline (predict the mean) | 0.396 | 0.411 | — |
| **LASSO (final model)** | **0.111** | **0.116** | **0.100 – 0.133** |
| Gradient Boosting | 0.119 | 0.119 | 0.102 – 0.140 |

- RMSE on log price is roughly a percentage error: a typical LASSO prediction is off by about **10–13%** of the sale price.
- The 95% CI for the difference between the two models (GB − LASSO) is −0.005 to 0.012 and includes zero, so neither model is clearly better. LASSO was chosen because it is simpler and interpretable.
- In the dashboard, an 80% prediction interval for a single home is roughly **−13% to +12%** around the point estimate, based on the model's errors on held-out homes.

## Data

- **Ames Housing Dataset** (De Cock, 2011): 1,460 residential sales in Ames, Iowa, 2006–2010, with 79 features.
- Same data as Kaggle's [House Prices – Advanced Regression Techniques](https://www.kaggle.com/c/house-prices-advanced-regression-techniques) `train.csv`.
- The notebooks load it automatically from OpenML (`fetch_openml(name="house_prices")`), so **no download or Kaggle account is needed** — only an internet connection.

## Repository structure

```
econ3916-final/
├── README.md                 # this file
├── requirements.txt          # pinned package versions
├── app.py                    # Streamlit dashboard
├── model.joblib              # trained LASSO pipeline + data used by the dashboard
└── notebooks/
    ├── milestone2_eda.ipynb        # exploratory data analysis
    └── milestone3_modeling.ipynb   # models, cross-validation, intervals, model export
```

## How to reproduce the headline number

### Option A: Google Colab (easiest)

1. Open `notebooks/milestone3_modeling.ipynb` on GitHub and click **Open in Colab**.
2. Click **Runtime → Run all**.
3. The results table and the bootstrap interval table show the numbers above. The train/test split, cross-validation folds and bootstrap all use `random_state=42`, so the results are reproducible.

### Option B: on your own computer

Requires Python 3.13.

```bash
git clone https://github.com/shanshiny06/econ3916-final.git
cd econ3916-final
pip install -r requirements.txt
pip install jupyter
jupyter notebook notebooks/milestone3_modeling.ipynb
```

### Run the dashboard locally

```bash
streamlit run app.py
```

## Method in brief

1. **Cleaning:** removed two homes over 4,500 sq ft that sold for under $200,000 (as recommended by De Cock, 2011). Recoded "structural" missing values (e.g. no pool, no garage) as `"None"`; imputed the rest (e.g. `LotFrontage`) with the training-set median inside the pipeline to avoid data leakage.
2. **Target:** log(SalePrice), because sale prices are strongly right-skewed.
3. **Split:** 80% training / 20% test. The test set was used only once, at the end.
4. **Models:** LASSO and Gradient Boosting, each tuned with 5-fold cross-validation on the training set.
5. **Uncertainty:** 2,000 bootstrap resamples of the test set for confidence intervals on RMSE; prediction intervals in the dashboard come from the quantiles of held-out test errors.

## When this model should not be trusted

- Homes **outside Ames** or sales **after 2010**: the housing market has changed since the data were collected.
- **Very large, very expensive or unusual homes**: there are few examples in the data, and the model under-predicts some of the most expensive homes.
- **Non-standard sales** such as foreclosures or partial sales.
- To notice failure in use, compare predictions with actual sale prices as new sales come in; if the typical error rises well above ~12%, the model should be retrained.

## AI use

AI assistance (Claude) was used throughout this project, as permitted by the course. Where AI output was checked, corrected or rejected is documented in the AI methodology appendix submitted with the report.

## Reference

De Cock, D. (2011). Ames, Iowa: Alternative to the Boston Housing Data as an End of Semester Regression Project. *Journal of Statistics Education*, 19(3).
