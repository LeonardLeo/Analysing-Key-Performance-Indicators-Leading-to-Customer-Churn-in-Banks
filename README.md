# Bank Customer Churn Analysis

The question behind this project is whether a bank can identify customers likely to leave from information available before they do. The dataset contains 10,000 customer records and 2,038 recorded exits. It also contains a complaint flag that almost exactly matches the eventual outcome, making feature availability central to the analysis.

## What the data shows

Churn varies across customer groups. Germany has an observed churn rate of 32.4%, compared with 16.2% in France and 16.7% in Spain. These figures describe the supplied sample rather than the causes of customer attrition.

The complaint indicator matches the exit outcome in 9,986 of 10,000 records:

| Complaint recorded | Retained | Exited |
| --- | ---: | ---: |
| No | 7,952 | 4 |
| Yes | 10 | 2,034 |

The collection dates and timing of complaints are not documented. Including this flag could introduce information unavailable when a retention decision needs to be made.

## Model evaluation

The analysis compares three feature scenarios: account characteristics only; additional satisfaction and card information; and a complaint-inclusive stress test. Identifiers, surnames and row numbers are excluded in every scenario.

Preprocessing is fitted on 6,000 training observations. Validation uses 2,000 separate observations for model and threshold selection, and the remaining 2,000 form the test split. The account-profile scenario is also evaluated across five fixed random splits.

| Account-profile model | Mean average precision | Observed range | Mean ROC AUC |
| --- | ---: | ---: | ---: |
| Prior baseline | 0.204 | 0.204–0.204 | 0.500 |
| Logistic regression | 0.461 | 0.430–0.488 | 0.762 |
| Histogram gradient boosting | 0.705 | 0.670–0.739 | 0.865 |
| Random forest | 0.686 | 0.646–0.724 | 0.860 |

![Average precision across five random holdouts](docs/figures/repeated-holdout.svg)

The selected gradient-boosting model achieved average precision of 0.704, ROC AUC of 0.867 and Brier loss of 0.102 on the seed-42 test partition. Adding the complaint flag to the extended features raised average precision to 0.996. The latter is a sensitivity result, not evidence of a deployable churn predictor.

Repeated random holdouts overlap, so their ranges are not independent confidence intervals. There are no transaction dates or independent external cohorts with which to establish prospective performance.

## Retention decisions

Thresholds are chosen on validation data using hypothetical false-negative and false-positive costs.

| Relative cost of missing a churner | Flagged | Precision | Recall |
| --- | ---: | ---: | ---: |
| 1:1 | 219 | 81.7% | 43.9% |
| 2:1 | 368 | 65.5% | 59.1% |
| 5:1 | 779 | 43.1% | 82.4% |
| 10:1 | 1,050 | 35.4% | 91.2% |

At the 5:1 threshold, false-positive rates vary from 21.7% in France to 46.4% in Germany. The subgroup results are useful for investigating model behaviour, but they do not certify fairness or show that an intervention will retain a customer.

## Interactive analysis

[Download the self-contained HTML dashboard](docs/dashboard.html) and open it locally in a browser.

The offline report provides six views: overview, customer segments, model comparisons, retention decisions, reliability and methodology. Select a feature scenario, a customer segment or a relative cost assumption to inspect the corresponding results.

The [Power BI report](interactive%20exploratory%20data%20analysis/Bank_Customer_Churn_Analysis.pbix) provides a separate view of customer characteristics.

## Reproduce the analysis

```bash
python -m pip install -r requirements-analysis.txt
python -m pytest -q tests
python churn_analysis.py
python figure.py
```

Open `results/churn/dashboard.html` in a browser. The analysis also produces aggregate JSON, precision-recall curves, calibration and geography plots. The committed [aggregate measurements](docs/results.json) record the source checksum and seed-specific results.

The supplied CSV is consistent with the schema of the [Bank Customer Churn dataset on Kaggle](https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn). Exact upstream file identity, collection provenance and redistribution rights have not been independently established. The report does not export customer identifiers or individual predictions.

[Verification workflow](https://github.com/LeonardLeo/Analysing-Key-Performance-Indicators-Leading-to-Customer-Churn-in-Banks/actions)
