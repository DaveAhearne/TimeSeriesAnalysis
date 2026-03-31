# Using Time Series Analysis for Sales and Demand Forecasting

A topic project completed as part of the [Cambridge Data Science Career Accelerator](https://onlinecareeraccelerators.pace.cam.ac.uk/cambridge-data-science-career-accelerator) (C301, Weeks 9 & 10).

The project applies and compares classical, machine learning, deep learning, and hybrid forecasting models to Nielsen BookScan weekly sales data, with the goal of supporting independent publishers in making data-driven decisions about print volumes, stock control, and title investment.

## Problem Statement

Small to medium-sized independent publishers face significant financial risk from inaccurate demand forecasting. Without reliable predictions, overstocking leads to wasted investment and understocking results in missed sales. Historical sales data from Nielsen BookScan provides an opportunity to build models that reduce this uncertainty and improve procurement and reprinting decisions.

## Dataset

Two Nielsen BookScan datasets were provided, covering weekly retail print book sales tracked at point of sale across approximately 90% of UK retail outlets. Data was resampled to ensure all weeks were present (missing weeks filled with zero), ISBNs were converted to strings, and dates to datetime objects.

Two titles were selected for deep analysis based on long sales histories with clear seasonal patterns extending beyond 2024:

| Title                      | Characteristics                                                   |
|----------------------------|-------------------------------------------------------------------|
| The Alchemist              | Stationary series, early decline then growth, strong annual seasonality, occasional external spikes |
| The Very Hungry Caterpillar | Non-stationary upward trend, strong annual seasonality, high volatility and irregular demand events |

Both series exhibit strong autocorrelation at lag 1 and lag 52 in ACF/PACF plots, confirming yearly seasonality. All modelling used data from 2012 onwards, with the final 32 weeks held out as a test set.

## Exploratory Data Analysis

STL decomposition was applied to both titles on raw and log-transformed weekly data, separating trend, seasonality, and residuals. Key findings:

Both titles show strong annual seasonality with residuals containing little structure beyond occasional outliers, indicating trend and seasonality account for most variation. The Hungry Caterpillar has an upward trend while The Alchemist shows a non-monotonic trend — an early decline followed by recovery and growth, likely driven by external events such as media attention or influencer recommendations.

ADF stationarity tests confirmed The Alchemist is stationary (p = 6.29e-17) while The Hungry Caterpillar is not (p = 0.21). First-order differencing was applied to The Hungry Caterpillar, after which the series became stationary (p = 7.99e-22).

Comparing sales across the 1–12 year and 12–24 year periods, patterns remain broadly similar but earlier years show generally higher sales, possibly reflecting shifts toward audiobooks or e-readers, or declining relevance of older formats.

## Methods

### Classical: AutoARIMA / SARIMA

AutoARIMA was used to select SARIMA orders for each title. The Alchemist used `SARIMA(1,0,2)(2,0,0,52)`, capturing short-term persistence and strong annual seasonality. The Hungry Caterpillar used `SARIMA(5,1,0)(1,0,2,52)` with first-order differencing to account for its non-stationary trend.

Ljung–Box p-values of 0.96 and 0.84 respectively confirmed little remaining autocorrelation in the residuals. Residuals were approximately centred at zero for both titles though QQ plots showed tail deviations, indicating the models struggle with large irregular demand spikes. Confidence intervals widened considerably over the forecast horizon, particularly for The Hungry Caterpillar.

### Machine Learning: XGBoost

A 52-week lookback window was used to capture annual seasonality. Lag features were engineered from the previous year's weekly sales. Hyperparameters were optimised using `GridSearchCV`. The tuned model tracked short-term fluctuations closely and substantially outperformed its baseline.

### Deep Learning: LSTM

An LSTM model was built using Keras and tuned with KerasTuner's Hyperband search strategy. Despite tuning, the LSTM smoothed most short-term spikes and struggled with the irregular demand patterns in both series. Performance was substantially weaker than XGBoost.

### Hybrid Models

Two hybrid approaches were tested combining SARIMA and LSTM:

**Sequential hybrid:** AutoARIMA modelled the main series structure and an LSTM was trained on the residuals to capture remaining patterns. This improved on the standalone LSTM but did not match XGBoost.

**Parallel hybrid:** SARIMA and LSTM forecasts were averaged using varying weight combinations. Exhaustive weight combinations were tested. For The Alchemist the best results came from 100% SARIMA weighting; for The Hungry Caterpillar, 100% LSTM. In both cases blended combinations performed worse than the best individual model, indicating simple weighted averaging does not effectively combine the strengths of each approach.

### Monthly Forecasting

Data was aggregated to monthly sales and models were used to forecast the next 8 months, reducing short-term noise to focus on broader demand trends. Monthly SARIMA outperformed XGBoost for both titles, as aggregation removes the short-term signals that XGBoost relies on, while SARIMA's explicit modelling of trend and seasonality remains effective at longer horizons.

## Results

### Weekly Forecasting (32-week test set)

| Model                          | The Alchemist MAE | The Alchemist MAPE | Hungry Caterpillar MAE | Hungry Caterpillar MAPE |
|--------------------------------|-------------------|---------------------|------------------------|--------------------------|
| SARIMA (AutoARIMA)             | 142.96            | 25.95%              | 348.71                 | 18.00%                   |
| XGBoost (untuned)              | 105.80            | 17.86%              | 322.18                 | 16.01%                   |
| **XGBoost (tuned)**            | **41.52**         | **7.31%**           | **80.01**              | **4.11%**                |
| LSTM (untuned)                 | 156.19            | 23.81%              | —                      | —                        |
| LSTM (tuned)                   | 197.80            | 34.22%              | 555.92                 | 24.96%                   |
| Sequential SARIMA + LSTM       | 143.18            | 26.00%              | 348.23                 | 18.01%                   |
| Parallel SARIMA + LSTM (50/50) | 155.61            | 27.06%              | 953.52                 | 40.18%                   |

Tuned XGBoost was the clear best model for weekly forecasting across both titles.

### Monthly Forecasting (8-month test set)

| Model    | The Alchemist MAE | The Alchemist MAPE | Hungry Caterpillar MAE | Hungry Caterpillar MAPE |
|----------|-------------------|--------------------|------------------------|--------------------------|
| XGBoost  | 845.76            | 36.81%             | 2880.92                | 29.75%                   |
| **SARIMA** | **751.36**      | **32.24%**         | **1956.89**            | **20.28%**               |

SARIMA outperformed XGBoost for both titles at the monthly horizon.

## Key Findings

**XGBoost dominated short-term weekly forecasting.** Its 52-week lag features gave it the ability to learn seasonal patterns directly from data, and hyperparameter tuning reduced MAE from 105.80 to 41.52 for The Alchemist and from 322.18 to 80.01 for The Hungry Caterpillar — improvements of around 60% in both cases.

**LSTM underperformed despite tuning.** The model struggled with the spiky, irregular nature of book sales demand. Tuning made The Alchemist results worse, suggesting the model overfitted to smooth patterns and could not generalise to large demand events.

**Hybrid models did not improve on the best individual models.** The sequential hybrid improved on standalone LSTM but not XGBoost. Parallel averaging consistently degraded performance, with optimal weights collapsing to 100% of one model in both cases, suggesting the two approaches capture incompatible signal types that do not benefit from combination.

**SARIMA is better suited to longer-horizon forecasting.** Monthly aggregation removes the short-term signals that give XGBoost its advantage. SARIMA's explicit parameterisation of trend and seasonal structure makes it more reliable over longer, smoother horizons.

**Both series show irregular demand spikes that models struggle to capture.** These likely reflect external events — media coverage, influencer recommendations, curriculum adoption — which are not predictable from historical sales patterns alone. Incorporating external signals would be a natural extension.

## Method Comparison

| Model              | Best Use Case             | Strengths                                        | Limitations                                           |
|--------------------|---------------------------|--------------------------------------------------|-------------------------------------------------------|
| AutoARIMA / SARIMA | Monthly or longer horizons | Explicit trend/seasonality modelling, interpretable | Smooths spikes, widens intervals over time            |
| XGBoost (tuned)    | Weekly short-term          | Captures fluctuations, highly tuneable            | Requires feature engineering, loses advantage monthly |
| LSTM               | —                          | Theoretically suited to sequences                 | Struggled with irregular spikes, sensitive to tuning  |
| Sequential Hybrid  | —                          | Improves on LSTM baseline                         | Does not match XGBoost                                |
| Parallel Hybrid    | —                          | Flexible weighting                                | Averaging degrades both models                        |

## Libraries

```python
pandas
numpy
matplotlib
statsmodels
pmdarima
xgboost
tensorflow / keras
keras-tuner
scikit-learn
scipy
```

## Structure

```
├── Ahearne_David_CAM_C301_Week_9_10_Topic_project.ipynb   # Full analysis notebook
├── Ahearne_David_CAM_C301_Week_9_10_Topic_project.pdf     # Written report
└── README.md
```