# Machine Learning-Based Diabetes Prediction Using Apache Spark MLlib

![Apache Spark](https://img.shields.io/badge/Apache%20Spark-3.x-E25A1C?style=flat&logo=apachespark&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)
![PySpark](https://img.shields.io/badge/PySpark-MLlib-orange?style=flat)
![University](https://img.shields.io/badge/ADA%20University-Big%20Data%20Project-blue?style=flat)

A scalable Big Data analytics and machine learning pipeline built with **Apache Spark (PySpark & MLlib)** to predict diabetes risk from large-scale clinical and demographic records. Developed as a group project at **ADA University** (School of Information Technologies and Engineering).

---

## Table of Contents
- [Overview](#overview)
- [Dataset Description](#dataset-description)
- [System Architecture & Pipeline](#system-architecture--pipeline)
- [Model Performance & Key Findings](#model-performance--key-findings)
- [Repository Structure](#repository-structure)
- [Getting Started](#getting-started)
- [Limitations & Future Work](#limitations--future-work)
- [Team Members](#team-members)
- [References](#references)

---

## Overview

Diabetes is a rapidly growing chronic metabolic disorder requiring scalable analytical solutions as healthcare records expand in volume and complexity. Traditional single-node tools often face memory bottlenecks when processing large clinical datasets. 

This project leverages **Apache Spark's in-memory distributed processing engine** and **Spark MLlib** to:
1. Ingest, clean, and analyze **100,000 structured healthcare records**.
2. Identify key clinical and demographic predictors correlated with diabetes.
3. Build, train, and evaluate end-to-end classification pipelines using **Logistic Regression**, **Random Forest**, and **Gradient Boosted Trees (GBT)**.

---

## Dataset Description

The project utilizes `diabetes_dataset.csv`, containing **100,000 patient records** across **16 attributes** spanning the years **2015–2022**.

- **Target Variable:** `diabetes` (Binary: `0` = No Diabetes [91,500 records / 91.5%], `1` = Diabetes [8,500 records / 8.5%])
- **Demographic & Geographic Features:** `year`, `gender`, `age`, `location`, and one-hot encoded race indicators (`race:AfricanAmerican`, `race:Asian`, `race:Caucasian`, `race:Hispanic`, `race:Other`)
- **Medical History & Lifestyle:** `hypertension`, `heart_disease`, `smoking_history`
- **Clinical Measurements:** `bmi`, `hbA1c_level`, `blood_glucose_level`

---

## System Architecture & Pipeline

The workflow is implemented in Google Colab using **PySpark** and follows a modular Spark ML pipeline:

```text
Raw CSV (100k rows) 
   │
   ▼
SparkSession & Schema Validation (Data Cleaning & Null/Duplicate Checks)
   │
   ▼
Exploratory Data Analysis (Correlation Matrix, Distributions & Visualizations)
   │
   ▼
Feature Engineering Pipeline (StringIndexer + VectorAssembler)
   │
   ▼
Train / Test Split (80% Training / 20% Testing, seed=42)
   │
   ▼
Spark MLlib Models (Logistic Regression | Random Forest | Gradient Boosted Trees)
   │
   ▼
Evaluation (Accuracy, Weighted F1-Score, ROC-AUC, Confusion Matrix)
```

---

## Model Performance & Key Findings

### 1. Feature Correlation Analysis
Clinical markers demonstrated significantly stronger linear correlation with diabetes compared to demographic features:
- **Blood Glucose Level:** `0.42`
- **HbA1c Level:** `0.40`
- **Age:** `0.26`
- **BMI:** `0.21`

### 2. Classification Results (80/20 Split)

| Model | Accuracy | Weighted F1-Score | ROC-AUC | Misclassifications (out of 20,000 test records) |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | `0.9598` | `0.9569` | `0.9604` | 806 (169 FP, 637 FN) |
| **Random Forest** | `0.9714` | `0.9687` | `0.9522` | 574 |
| **Gradient Boosted Trees (GBT)** | **`0.9714`** | **`0.9687`** | **`0.9734`** | **574** |

- **Best Overall Model:** **Gradient Boosted Trees (GBT)** achieved the highest discriminative capability with an **ROC-AUC of 0.9734** and an accuracy of **97.14%**.
- **Clinical Insight:** Tree-based ensemble methods capture non-linear thresholds in `hbA1c_level` and `blood_glucose_level` far more effectively than linear models.

---

## Repository Structure

> *Note: Update filenames below if you rename the source files before pushing to GitHub.*

```text
├── notebooks/
│   └── diabetes_prediction_spark.ipynb    # Full PySpark implementation, EDA, & model evaluation
├── report/
│   └── IEEE_Diabetes_Prediction_Spark.pdf # Formal IEEE conference-style project report
├── data/
│   └── diabetes_dataset.csv               # Clinical & demographic dataset (100,000 rows)
└── README.md                              # Project documentation
```

---

## Getting Started

### Prerequisites
- Python 3.8+
- Apache Spark / PySpark (`pyspark`)
- Java Development Kit (JDK 8 or 11)
- Data visualization & manipulation libraries: `pandas`, `numpy`, `matplotlib`, `seaborn`

### Installation & Running Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/<your-username>/<your-repo-name>.git
   cd <your-repo-name>
   ```

2. **Install dependencies:**
   ```bash
   pip install pyspark pandas numpy matplotlib seaborn jupyter
   ```

3. **Run the Jupyter Notebook:**
   ```bash
   jupyter notebook notebooks/diabetes_prediction_spark.ipynb
   ```
   *(Alternatively, upload the `.ipynb` file directly to **Google Colab**—no manual Spark installation is required as Colab configures the environment automatically.)*

---

## Limitations & Future Work

- **Class Imbalance:** The dataset exhibits an imbalance (`91.5%` non-diabetic vs. `8.5%` diabetic). Future iterations will incorporate class weighting (`weightCol`), SMOTE/undersampling, and decision-threshold tuning to further minimize **False Negatives** in clinical screening.
- **Hyperparameter Optimization:** Implementing `CrossValidator` and `ParamGridBuilder` in Spark MLlib for systematic hyperparameter tuning.
- **Multi-Node Cluster Benchmarking:** Extending experiments from single-node Colab execution to multi-node cloud clusters (e.g., AWS EMR or Databricks) to benchmark horizontal scaling performance.

---

## Team Members

**School of Information Technologies and Engineering, ADA University (Baku, Azerbaijan)**

- **Elshad Sabziyev** — *esabziyev17992@ada.edu.az*
- **Samir Mammadov** — *smammadov18020@ada.edu.az*
- **Farid Huseynli** — *fhuseynli14025@ada.edu.az*
- **Mehman Abbasov** — *mabbasov17965@ada.edu.az*

---

## References

1. Apache Spark MLlib Documentation: [https://spark.apache.org/mllib/](https://spark.apache.org/mllib/)
2. Breiman, L. (2001). *Random Forests*. Machine Learning, 45(1), 5–32.
3. Friedman, J. H. (2001). *Greedy Function Approximation: A Gradient Boosting Machine*. Annals of Statistics, 29(5), 1189–1232.