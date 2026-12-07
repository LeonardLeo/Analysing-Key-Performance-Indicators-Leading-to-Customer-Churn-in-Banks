# Bank Customer Churn Analysis

I wanted to understand why customers leave a bank and how well their account details could help identify customers at risk of leaving. I was also interested in what those predictions would mean for a retention team that can only contact a limited number of customers.

The data covers 10,000 customers, of whom 2,038 left the bank. I used Python to compare classification models and examine how their results varied across customer groups. The [interactive report](docs/dashboard.html) can be downloaded and opened in a browser.

![Bank customer churn overview](docs/screenshots/overview_1440.jpg)

## Customer characteristics

![Customer segment comparison](docs/screenshots/segments_1440.jpg)

The observed churn rate was 20.38%. Germany had the highest rate of the three countries in the file, at 32.4%, compared with 16.2% in France and 16.7% in Spain.

![Observed churn rates by geography with Wilson intervals](docs/figures/geography.jpg)

I also examined the relationship between churn and age, gender, number of products and account activity. The differences between groups describe the customers in this dataset; they do not establish why an individual customer leaves.

## Which features should the models use?

While examining the data, I noticed that the complaint flag matched the exit outcome in 9,986 of the 10,000 records.

| Complaint recorded | Retained | Exited |
| --- | ---: | ---: |
| No | 7,952 | 4 |
| Yes | 10 | 2,034 |

The file does not say when the complaints were recorded. If a complaint is entered after the customer has decided to leave, it would not be useful for identifying that customer beforehand. I therefore compared models under three feature scenarios: account characteristics; account characteristics plus satisfaction, card and points information; and those fields with the complaint flag included.

![Feature scenario comparison](docs/screenshots/models_1440.jpg)

![Average precision by feature scenario](docs/figures/feature-availability.jpg)

The gradient-boosting model's average precision rose from 0.704 using account characteristics to 0.996 with the complaint flag and additional fields. This is a strong indication that feature availability matters, rather than evidence that the bank can reliably predict nearly every exit in advance.

## Model performance

I trained the models on 6,000 customer records, used 2,000 for validation and evaluated the results on the remaining 2,000. Customer IDs, surnames and row numbers are excluded from model features.

![Precision-recall curves for account-profile models](docs/figures/precision-recall.jpg)

Histogram gradient boosting had the highest average precision on the validation set in the account-profile scenario. Its test average precision was 0.704, ROC AUC was 0.867 and Brier loss was 0.102.

To examine how much the results depended on the random split, I also ran the account-profile experiment with five fixed seeds.

![Average precision across five random holdouts](docs/figures/repeated-holdout.svg)

| Model | Mean average precision | Observed range | Mean ROC AUC |
| --- | ---: | ---: | ---: |
| Prior baseline | 0.204 | 0.204–0.204 | 0.500 |
| Logistic regression | 0.461 | 0.430–0.488 | 0.762 |
| Histogram gradient boosting | 0.705 | 0.670–0.739 | 0.865 |
| Random forest | 0.686 | 0.646–0.724 | 0.860 |

These are overlapping random holdouts of the same dataset, so the ranges show sensitivity to the split rather than independent confidence intervals.

## Prioritising retention contacts

![Retention thresholds and simulated contact capacity](docs/screenshots/decisions_1440.jpg)

A model can rank customers by predicted risk, but a bank may not have the resources to contact everyone. I ranked the 2,000 test customers by their account-profile model scores and examined how many of the 408 recorded exits fell into each contact budget.

| Contact capacity | Customers selected | Recorded exits selected | Precision | Recall | Lift over random |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5% | 100 | 91 | 91.0% | 22.3% | 4.46 |
| 10% | 200 | 167 | 83.5% | 40.9% | 4.09 |
| 20% | 400 | 249 | 62.3% | 61.0% | 3.05 |
| 30% | 600 | 302 | 50.3% | 74.0% | 2.47 |
| 40% | 800 | 338 | 42.3% | 82.8% | 2.07 |

For a budget of 200 contacts, random selection would include 40.8 customers with recorded exits in expectation. Ranking by the model's scores identifies 167. This measures the quality of the ranking; actual retention rates would require a separate intervention experiment.

I also compared thresholds selected on validation data using four hypothetical costs of missing a churner relative to a false alert.

| Relative cost | Flagged | Precision | Recall |
| --- | ---: | ---: | ---: |
| 1:1 | 219 | 81.7% | 43.9% |
| 2:1 | 368 | 65.5% | 59.1% |
| 5:1 | 779 | 43.1% | 82.4% |
| 10:1 | 1,050 | 35.4% | 91.2% |

## Reliability across customer groups

![Calibration and subgroup error diagnostics](docs/screenshots/reliability_1440.jpg)

![Observed and predicted churn probabilities](docs/figures/calibration.jpg)

At the 5:1 threshold, the false-positive rate was 21.7% in France and 46.4% in Germany. I included subgroup error rates and calibration results because a single overall score can hide differences in model behaviour. These diagnostics are not a fairness certification.

## Mobile report

<p align="center">
  <img src="docs/screenshots/overview_390.jpg" width="290" alt="Churn overview on mobile" />
  <img src="docs/screenshots/segments_390.jpg" width="290" alt="Customer segments on mobile" />
</p>
<p align="center">
  <img src="docs/screenshots/models_390.jpg" width="290" alt="Model comparison on mobile" />
  <img src="docs/screenshots/decisions_390.jpg" width="290" alt="Retention decisions on mobile" />
</p>
<p align="center">
  <img src="docs/screenshots/reliability_390.jpg" width="290" alt="Reliability on mobile" />
  <img src="docs/screenshots/method_390.jpg" width="290" alt="Methodology on mobile" />
</p>

## Data and methodology

![Data partitions and validation methodology](docs/screenshots/method_1440.jpg)

The [CSV](Customer-Churn-Records.csv) has the schema of the [Bank Customer Churn dataset on Kaggle](https://www.kaggle.com/datasets/radheshyamkollipara/bank-customer-churn). Its exact upstream identity, collection dates and redistribution terms are unverified. Without observation dates or an external cohort, the model results describe random holdout performance rather than prospective accuracy.

The [Power BI report](interactive%20exploratory%20data%20analysis/Bank_Customer_Churn_Analysis.pbix) provides a separate exploration of customer characteristics. The Python report uses aggregate results and does not publish individual predictions or customer identifiers.

## Run the analysis

```bash
python -m pip install -r requirements-analysis.txt
python -m pytest -q tests
python churn_analysis.py
python figure.py
```

Open `results/churn/dashboard.html` in a browser. The analysis saves aggregate metrics, model comparison figures, calibration results and the source checksum. The [published aggregate measurements](docs/results.json) contain the split-specific results and contact-budget calculations.

The [validation run](https://github.com/LeonardLeo/Analysing-Key-Performance-Indicators-Leading-to-Customer-Churn-in-Banks/actions/runs/47925706040) passed 14 tests and 18 browser view checks at three screen widths, including automated accessibility checks. All 12 application screenshots and five analytical figures are based on the generated analysis.
