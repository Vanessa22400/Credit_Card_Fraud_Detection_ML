# Credit Card Fraud Detection: Machine Learning & Risk Analytics

*From fraud classification to investigation prioritization, combining predictive models, operational risk scenarios, and interactive Business Intelligence.*

**Author:** Vanessa Donato  
**Dataset:** 284,807 credit card transactions, including 492 fraud cases (0.17%)  
**Tools:** Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Power BI, DAX, Microsoft Fabric  
**Methods:** Exploratory Data Analysis, Logistic Regression, Random Forest, Precision-Recall Analysis, Precision@K, Recall@K, Cost-Sensitive Analysis

**Explore the project:** [Full Analysis Notebook](notebooks/Fraud_Risk_Analytics.ipynb) | [Power BI Dashboard & Documentation](bi/README.md) | [BI Prediction Dataset](data/fraud_bi_predictions.csv) | [Original Dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

---

## Key Results

| Area | Result | Business relevance |
| --- | --- | --- |
| Fraud detection | **ROC-AUC 0.9524; Average Precision 0.8515** | Random Forest performance on the test set |
| Investigation prioritization | **84 of 98 fraud cases detected** | Top 100 highest-risk transactions, equivalent to 85.7% recall |
| Alert quality | **84.0% Precision@100** | 84 fraud cases and 16 false alerts within 100 investigations |
| Fraud value coverage | **82.8%** | 8,813.21 of 10,644.93 in fraudulent transaction value included among prioritized alerts |
| Simulated operational cost | **380 vs. 460 units** | Random Forest vs. Logistic Regression at K = 100 under the moderate (20:1) scenario |
| Business Intelligence | **Two-page interactive dashboard** | Investigate model performance, fraud value, investigation capacity, and cost assumptions |

**Important:** Cost scenarios use hypothetical units, not actual operating expenses. Fraud transaction amounts are not confirmed financial losses or savings. The test results are from a previously examined partition, not a completely untouched holdout.

---

## Business Context

Credit card fraud detection is not simply a matter of identifying as many suspicious transactions as possible. Financial institutions must also manage investigation workload, the risk of missing fraud, and the impact of false alerts on legitimate customers.

This creates a practical business question:

**How can we prioritize high-risk transactions to detect more fraud while controlling false alerts and operational costs?**

My interest in this problem also comes from experience in sales and startup environments, where payment issues and occasional fraud cases have practical operational consequences.

The analysis connects predictive modeling with investigation capacity, simulated cost trade-offs, and financial value coverage, using Power BI to make these decisions easier to explore.

## Dataset & Exploratory Insights

The [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) contains transactions made by European cardholders over two days in September 2013. It includes 28 PCA-anonymized features, elapsed transaction time, transaction amount, and a fraud indicator.

- **Extreme class imbalance:** Only 492 of 284,807 transactions (0.17%) are fraudulent. A model could achieve high accuracy while identifying almost no fraud.
- **Skewed transaction amounts:** Most transactions are relatively small, with a much smaller number of high-value transactions.
- **Different amount patterns:** Fraudulent transactions have a lower median amount than legitimate ones (9.25 vs. 22.00), but a higher mean (122.21 vs. 88.29) and 90th percentile (346.75 vs. 202.72). Amount alone does not clearly separate the classes.

![Class distribution](images/class_distribution.png)

**Figure 1:** Class distribution highlighting the rarity of fraudulent transactions. A logarithmic scale makes both classes visible.

## Modeling & Evaluation

The analysis compares **Logistic Regression**, as an interpretable baseline, with **Random Forest**, which can capture more complex relationships. Both models use class weighting to address imbalance.

Data is divided into stratified training (60%), validation (20%), and test (20%) sets. Model comparison and investigation strategy selection are performed on the validation set. The original test partition is retained for comparability with the earlier project version.

At the default classification threshold of 0.50, the models show different trade-offs on validation data:

| Validation metric | Logistic Regression | Random Forest |
| --- | ---: | ---: |
| Fraud precision | 6% | 96% |
| Fraud recall | 90% | 70% |
| ROC-AUC | 0.9747 | 0.9470 |
| Average Precision | 0.6831 | 0.8084 |

Logistic Regression detects more fraud at the default threshold but produces many additional false alerts. Random Forest offers more precise alerts and stronger Average Precision, making it worth investigating as a prioritization model rather than relying on a fixed threshold.

![Precision-Recall curves](images/precision_recall_validation.png)

**Figure 2:** Precision-Recall curves on the validation set, showing how alert precision changes as fraud recall increases.

## From Model Scores to Risk Decisions

### Investigation Capacity

Instead of treating every transaction above a fixed score as an alert, the analysis ranks transactions by model score and compares the **top 50, 100, and 200** cases. This gives both models the same investigation capacity.

On the validation set, Random Forest identifies **80 of 99 fraud cases** among the top 100 alerts. Under the moderate cost assumptions, this capacity provides the lowest simulated cost among the evaluated options.

The selected **Random Forest Top 100** strategy is then evaluated on the test set:

- **84 of 98 fraud cases detected**, with 85.7% recall and 84.0% precision.
- **16 false alerts** and 14 missed fraud cases.
- **380 simulated cost units**, compared with 460 for Logistic Regression at the same investigation capacity.

### Cost-Sensitive Analysis

Each investigation is assigned a hypothetical cost of 1 unit, while a missed fraud case costs either 20 units (moderate scenario) or 200 units (high-cost scenario). These assumptions allow comparison of investigation workload against missed fraud risk.

**The preferred investigation capacity depends on the cost scenario.** On validation data, K = 100 is preferable under the moderate scenario, while K = 200 becomes preferable under the high-cost scenario. This is why the project evaluates decisions, not only classification metrics.

### Fraud Value Coverage

Fraud recall measures the number of fraud cases identified, but not their associated transaction value. On the test set, Random Forest Top 100 captures **8,813.21 of 10,644.93** in fraudulent transaction value, equivalent to **82.8% coverage**. The remaining 1,831.72 is associated with missed fraud cases.

This distinction matters for risk analysis: identifying a high proportion of fraud cases does not necessarily mean covering the same proportion of fraudulent transaction value.

---

## Power BI: Fraud Risk & Operations Dashboard

To connect modeling results with operational decisions, I developed a two-page dashboard in **Microsoft Fabric / Power BI**, using **DAX measures** and a transaction-level CSV exported from Python.

### Fraud Overview

![Fraud Overview dashboard](images/power_bi/fraud_overview.png)

**Figure 3:** Test-set fraud monitoring, including transaction volume, fraud rate, detected fraud value, and value coverage under the selected Random Forest strategy.

### Model Performance & Operational Risk

![Model Performance dashboard](images/power_bi/model_performance.png)

**Figure 4:** Interactive comparison of Logistic Regression and Random Forest across investigation capacities and hypothetical cost scenarios.

The report lets users compare **K = 50, 100, or 200**, switch between **20:1 and 200:1** missed-fraud cost scenarios, and review dynamically calculated fraud detection, Precision@K, Recall@K, and simulated costs.

**[Explore the Power BI documentation and dashboard screenshots](bi/README.md)** | **[View the transaction-level prediction data](data/fraud_bi_predictions.csv)**

The dashboard is an analytical prototype based on historical test data, not a live fraud monitoring or transaction-blocking system.

## Business Implications

- **Investigation prioritization:** Rank alerts by risk score and evaluate how many fraud cases can be found with a fixed investigation capacity.
- **Operational cost trade-offs:** Adjust investigation capacity according to the relative cost of additional reviews and undetected fraud.
- **Financial exposure monitoring:** Track both the number of detected fraud cases and the value of associated transactions.
- **Decision support:** Use interactive KPIs to communicate model trade-offs to business and risk stakeholders.

These are potential applications of the analysis, not measured business savings or outcomes from a production deployment.

## Limitations & Next Steps

The dataset covers only two days in 2013, and PCA-anonymized features limit business interpretation. Stratified random splits do not test performance over time. The test partition had also been examined in an earlier project version, so reported test metrics should not be treated as a completely independent estimate of future performance.

Investigation costs are hypothetical, transaction values are not verified losses, and model scores have not been calibrated as fraud probabilities.

Future work could include **temporal validation and drift monitoring**, realistic business cost inputs, and regularly refreshed transaction and model data for the dashboard.

## Tools & Repository Structure

**Python:** Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn  
**Business Intelligence:** Microsoft Fabric, Power BI, DAX  
**Development:** Google Colab, GitHub

```text
Credit_Card_Fraud_Risk_Analytics/
├── bi/                     # Power BI documentation
├── data/                   # Exported test-set predictions for BI
├── images/                 # Notebook figures
│   └── power_bi/           # Dashboard screenshots
├── notebooks/              # Full analysis notebook
│   └── Fraud_Risk_Analytics.ipynb
├── requirements.txt
└── README.md
```

### Reproducing the Analysis

1. Download the original `creditcard.csv` dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud).
2. Install the Python dependencies listed in [`requirements.txt`](requirements.txt).
3. Open [`notebooks/Fraud_Risk_Analytics.ipynb`](notebooks/Fraud_Risk_Analytics.ipynb) in Google Colab and update the Google Drive file path to point to your copy of the dataset.
4. Run the notebook from top to bottom. The final section exports `fraud_bi_predictions.csv` for Power BI analysis.

## Conclusion

The main finding is that **the best fraud detection strategy depends on operational constraints, not only on predictive accuracy**. Random Forest prioritizes 84 fraud cases among 100 investigations on the test set, while cost scenarios and value coverage provide a broader view of risk.

Combining Machine Learning evaluation with Power BI makes those trade-offs easier to assess and communicate as business decisions.
