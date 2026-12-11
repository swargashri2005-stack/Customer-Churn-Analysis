# 📡 Customer Churn Analysis using Logistic Regression

> Predicting which telecom subscribers are about to leave, explaining _why_, and turning the answer into a retention strategy, with an interactive dashboard built into the notebook.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange) ![statsmodels](https://img.shields.io/badge/statsmodels-GLM-green) ![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626)

---

## 📌 Table of Contents

1. [Problem Statement](#-problem-statement)
2. [Dataset](#-dataset)
3. [Workflow](#-workflow)
4. [Results](#-results)
5. [Key Findings](#-key-findings)
6. [Interactive Dashboard](#-interactive-dashboard)
7. [Project Structure](#-project-structure)
8. [How to Run](#-how-to-run)
9. [Tech Stack](#-tech-stack)
10. [Limitations & Future Work](#-limitations--future-work)

---

## 🎯 Problem Statement

Customer churn (a subscriber cancelling or switching to a competitor) is costly: acquiring a new customer is typically **5–7× more expensive** than retaining one. This project builds a **supervised binary classifier** (`Churn = 1` will leave, `0` will stay) from demographics, services, contract terms and billing data, so the company can act _before_ customers leave instead of reacting afterwards.

## 🗂️ Dataset

Three tables merged on `customerID` (one-to-one, validated):

| File                                | Contents                                                                                                       |
| ----------------------------------- | -------------------------------------------------------------------------------------------------------------- |
| `churn_data.csv`                    | tenure, phone service, contract, paperless billing, payment method, monthly/total charges, **Churn (target)**  |
| `customer_data.csv`                 | gender, senior citizen, partner, dependents                                                                    |
| `internet_data.csv`                 | multiple lines, internet service, online security/backup, device protection, tech support, streaming TV/movies |
| `Telecom_Churn_Data_Dictionary.csv` | column descriptions                                                                                            |

- **7,043 customers × 21 columns**, baseline churn rate **26.6 %** (about a 3 : 1 class imbalance).
- **Data quality:** 11 rows had a blank `TotalCharges`. All had `tenure = 0` (just signed up, not yet billed), so they were dropped, leaving **7,032 customers**.

## 🔄 Workflow

1. **Merge & validate** the three tables.
2. **Data quality checks:** duplicates, hidden blank strings, type fixes.
3. **EDA:** churn rate by tenure band, contract, internet type, payment method, add-ons, and contract × internet heatmap.
4. **Preprocessing:** binary mapping, **stratified 70/30 split**, one-hot encoding, removal of redundant dummies, standardisation fitted on the training set only (no data leakage).
5. **Feature selection:** RFE (15 features) followed by an automated VIF / p-value elimination loop (VIF < 5, p < 0.05) using a `statsmodels` GLM.
6. **Threshold selection:** the cut-off is chosen on **training data only** with a profit (cost-benefit) curve, compared against precision = recall and sensitivity = specificity methods.
7. **Test-set evaluation:** ROC/AUC, confusion matrix, precision-recall, calibration, gain & lift.
8. **Robustness:** 5-fold stratified cross-validation and a benchmark against Random Forest and Gradient Boosting.
9. **Interpretation:** odds ratios with 95 % confidence intervals.
10. **Deployment-style outputs:** risk tiers, retention playbook, saved model (`.joblib`), single-customer scoring function and an interactive dashboard.

## 📊 Results

| Metric                   | Train | Test      |
| ------------------------ | ----- | --------- |
| AUC                      | 0.846 | **0.841** |
| Accuracy                 | 0.767 | 0.770     |
| Recall (churners caught) | 0.765 | **0.758** |
| Specificity              | 0.768 | 0.775     |
| Precision                | 0.544 | 0.549     |
| F1 (churn class)         | 0.636 | 0.637     |

- **Final model:** logistic regression with **13 features**, decision cut-off **0.30**.
- **Cross-validation AUC:** 0.844 ± 0.010, consistent with the test AUC, so there is no sign of overfitting.
- **Business value (illustrative):** on the 2,110 test customers, using the model at the 0.30 cut-off gives a net campaign value of about **+25,050 units**, versus **−21,350** for offering to everyone and 0 for doing nothing.

> The business-value figures depend on **assumed** values (offer cost = 50, customer value = 500, offer success rate = 30 %). Edit them in the configuration cell to match real company numbers.

## 🔍 Key Findings

Odds ratios from the final model (OR > 1 raises churn odds; OR < 1 lowers them):

| Factor                          | Odds ratio | Change in odds | Direction     |
| ------------------------------- | ---------- | -------------- | ------------- |
| Fiber optic internet            | 2.55       | +155 %         | 🔴 Risk       |
| Streaming movies                | 1.45       | +44 %          | 🔴 Risk       |
| Paperless billing               | 1.41       | +41 %          | 🔴 Risk       |
| Electronic-check payment        | 1.37       | +37 %          | 🔴 Risk       |
| Streaming TV                    | 1.34       | +34 %          | 🔴 Risk       |
| Multiple lines                  | 1.25       | +25 %          | 🔴 Risk       |
| Tech support                    | 0.65       | −35 %          | 🟢 Protective |
| Online security                 | 0.64       | −36 %          | 🟢 Protective |
| One-year contract               | 0.52       | −48 %          | 🟢 Protective |
| No internet service             | 0.50       | −50 %          | 🟢 Protective |
| Tenure (per standard deviation) | 0.43       | −57 %          | 🟢 Protective |
| Two-year contract               | 0.20       | −80 %          | 🟢 Protective |

**Business takeaways**

- Churn is concentrated in the **first year** of service and among **month-to-month** customers.
- **Fiber optic** is the biggest risk driver, which points to a price-vs-quality problem worth investigating.
- **Long contracts, tech support and online security** are the strongest retention levers.
- Odds ratios show _association, not causation_. Validate offers with an A/B test.

## 🧮 Interactive Dashboard

Section 13 of `main.ipynb` adds a point-and-click tool (built with `ipywidgets`). All of its code is inside the notebook:

| Tab                             | Features                                                                                                                                                                                                                                                                                                                               |
| ------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Customer Risk Calculator**    | Typed numeric inputs (tenure, monthly bill) and dropdowns for categorical fields. A **Calculate** button gives the churn probability gauge, risk tier, recommended action, top drivers and a **what-if simulator** that ranks retention actions by risk reduction. Includes preset customers and a loader for real test-set customers. |
| **Threshold & Profit Explorer** | Sliders for cut-off, offer cost, customer value and success rate, with live recall, precision and profit on the unseen test set.                                                                                                                                                                                                       |
| **Model Card**                  | One-page summary of the model, performance, drivers and limitations.                                                                                                                                                                                                                                                                   |

A static snapshot of the dashboard is also included in the notebook, so it appears in PDFs and GitHub previews.

<!-- Add screenshots after running the notebook:
![Dashboard](images/dashboard.png)
-->

## 📁 Project Structure

```
Customer Churn Analysis/
├── main.ipynb                          # full analysis + interactive dashboard (Section 13)
├── churn_data.csv                      # tenure, contract, billing, charges, target (Churn)
├── customer_data.csv                   # demographics
├── internet_data.csv                   # phone / internet / add-on services
├── Telecom_Churn_Data_Dictionary.csv   # column descriptions
├── churn_model.joblib                  # trained model artefact (created when the notebook is run)
├── requirements.txt                    # Python dependencies
└── README.md
```

> The dashboard code lives **inside `main.ipynb`** (Section 13), so no extra files are needed to use it.

## ▶️ How to Run

1. **Clone / download** the project and keep the 3 data CSV files in the **same folder** as `main.ipynb`.
2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
3. **Open the notebook** in Jupyter or VS Code
   ```bash
   jupyter notebook main.ipynb
   ```
   (In VS Code, open `main.ipynb`, select a Python kernel and click **Run All**.)
4. The dashboard appears under **Section 13**.

**Google Colab:** upload `main.ipynb` and the CSV files to the Colab session (the notebook also looks in `/content`), then Run All. `statsmodels` and `ipywidgets` are pre-installed.

> The live dashboard renders only while the notebook is running (in Jupyter, VS Code or Colab). On GitHub you will see the static snapshot from Section 13.1 instead.

## 🛠️ Tech Stack

- **Language:** Python
- **Data:** pandas, numpy
- **Visualisation:** matplotlib, seaborn
- **Modelling & evaluation:** scikit-learn, statsmodels
- **UI:** ipywidgets (Jupyter / Colab)
- **Persistence:** joblib

## ⚠️ Limitations & Future Work

**Limitations**

- Single snapshot of the data: no usage trends, complaints, call-centre contacts or competitor offers.
- Odds ratios show association, not causation.
- Profit estimates rely on assumed offer cost, customer value and success rate.
- `MonthlyCharges` and `TotalCharges` were removed for multicollinearity, so price effects are only captured indirectly.

**Future work**

- Add behavioural features and **survival analysis** (time-to-churn).
- Try regularised logistic regression, interaction terms (e.g. fiber × month-to-month) and tuned gradient boosting with SHAP.
- Deploy as a batch-scoring job or API and monitor drift and calibration.
- Run a controlled **uplift (A/B) test** to decide who should receive which offer.

---

## Author

**Swargashri Shit**

B.Tech in Information Technology  
Government College of Engineering and Ceramic Technology (GCECT), Kolkata

LinkedIn: [My Profile](https://www.linkedin.com/in/swargashri-shit-52b910376)

GitHub: [My Profile](https://github.com/swargashri2005-stack)
