# ( https://github.com/kirankumarchukka/ml_project_AgeDependencyRatioOfWorkingPopulation.git )
# 📊 Age Dependency Ratio of Working Population
### Time Series Analysis & Forecasting using Machine Learning

## 📌 Overview
This project analyzes and forecasts the **age dependency ratio of the working population** across multiple countries using historical data from the **World Bank**.
The goal is to understand long-term demographic trends and predict near-future dependency ratios using a structured **CRISP-DM** data science workflow.

## 🧠 Problem Statement
Age dependency ratios are a critical indicator for:
* Workforce planning
* Pension and social security systems
* Long-term economic policy
By analyzing historical trends and applying machine learning, this project supports **data-driven demographic planning**.

## 🔄 Methodology (CRISP-DM)
The project follows a real-world enterprise-style data science process:
1. **Business Understanding** – Define the demographic forecasting problem
2. **Data Understanding** – Explore country-level, year-wise dependency data
3. **Data Preparation** – Handle missing values and clean time-series data
4. **Exploratory Data Analysis (EDA)** – Trend, distribution, correlation, and stationarity analysis
5. **Modeling** – Train a Random Forest Regressor using historical data
6. **Evaluation** – Compare model performance against a naive baseline
7. **Insights & Visualization** – Interpret predictions and feature importance

## 📂 Project Structure
.
├── AgeDependencyRatioOfWorkingPopulation.py
├── AgeDependencyRatioOfWorkingPopulation.csv
├── README.md

## 📊 Data
* **Source**: World Bank DataBank
* **Type**: Country-level panel data (wide format)
* **Features**: Historical yearly age dependency ratios
* **Target**: Latest available year’s dependency ratio

## 🛠️ Technologies Used
* Python
* pandas, numpy
* scikit-learn
* matplotlib, seaborn, plotly
* statsmodels

## 🤖 Modeling Approach
* **Model**: Random Forest Regressor
* **Why Random Forest?**
  * Handles non-linearity
  * Robust to noise
  * No strict assumptions on data distribution
* **Features**: Previous years’ dependency ratios
* **Target**: Most recent year

## 📈 Model Evaluation
* **Baseline RMSE**: 16.59
* **Model Performance**:
  * RMSE: **1.32**
  * MAE: **0.94**
  * R²: **0.99**
The model significantly outperforms the baseline and explains **99% of the variance**, indicating excellent predictive accuracy.

## 🔍 Key Insights
* Age dependency ratios evolve **gradually over time**
* **Recent years are the strongest predictors** of near-future values
* Feature importance reflects **demographic inertia**, where recent trends dominate predictions

## ⚠️ Limitations
* Some countries have incomplete historical data
* External factors such as migration or policy changes are not included

## 📝 Blog Post
📖 Detailed explanation and insights are available here:
👉 [https://medium.com/@chukka.kirankumar111/age-dependency-ratio-a-machine-learning-case-study-86db5ed5e8ac](https://medium.com/@chukka.kirankumar111/age-dependency-ratio-a-machine-learning-case-study-86db5ed5e8ac)

## 🏁 Final Note

This project demonstrates an **end-to-end, real-world data science workflow**, combining strong analytical practices with clear communication for stakeholders.
