# Bank Customer Churn Analysis

A study of customer attrition using account characteristics, product ownership and customer activity. The supplied dataset contains 10,000 customer records, including 2,038 recorded exits. The analysis focuses on two questions: which observable account characteristics are associated with churn, and how much does apparent predictive performance depend on fields whose availability before exit is uncertain?

## Data and feature availability

The dataset contains a unique customer identifier, account characteristics, demographic fields, product information, a complaint indicator and the binary exit outcome. The identifier, surname and row number are excluded from every predictive model. The source file does not provide observation dates or an independently verified collection protocol.

The complaint indicator matches the exit outcome for 9,986 of 10,000 records. This makes it an important potential leakage signal, although the data alone cannot establish when complaints were recorded.

| Feature set | Purpose |
| --- | --- |
| Account profile | Credit score, geography, gender, age, tenure, balance, products, card ownership, activity and estimated salary |
| Additional fields | Adds satisfaction score, card type and earned points; availability timing remains uncertain |
| Complaint stress test | Adds the complaint flag to investigate how closely it tracks the outcome |

The first set is a conservative modelling scenario, not proof that every field was recorded before churn. No model is presented as validated for live deployment.

## Evaluation

The analysis creates disjoint stratified training, validation and test partitions (60%, 20%, 20%). Preprocessing is fitted on training observations only. A prior-probability baseline, logistic regression, histogram gradient boosting and random forest are compared across feature sets. The account-profile model is selected using validation average precision, and the illustrative intervention threshold is chosen on validation data. Test results include average precision, ROC AUC, Brier score and classification measures.

Customer-level results are not exported. Geographic, age, product and activity segments are described with counts and observed churn proportions. Hypothetical false-negative versus false-positive cost ratios illustrate threshold trade-offs; they do not establish actual retention gains.

## Run the analysis

```bash
python -m venv .venv
# Activate the virtual environment for your operating system.
python -m pip install -r requirements-analysis.txt
python -m pytest -q tests
python churn_analysis.py
```

The analysis runs five fixed-seed repeated holdouts of the account-profile models, reports subgroup errors at the validation-selected threshold, and writes an offline interactive dashboard, aggregate JSON and four visualisations to `results/churn/`: feature-set comparison, precision-recall curves, geographic churn proportions and probability calibration. The original Power BI report remains available as additional analytical material. The Python evaluation is the reproducible modelling reference.

The dataset is supplied with this repository; its upstream licence and collection provenance require confirmation before redistribution or operational reuse. No causal conclusions are drawn from this observational data.

Open `results/churn/dashboard.html` to explore segments, feature scenarios, repeated-holdout performance and retention threshold trade-offs. Overlapping random holdouts measure split sensitivity, not independent uncertainty or prospective validation. Subgroup error rates are descriptive and do not certify fairness.
