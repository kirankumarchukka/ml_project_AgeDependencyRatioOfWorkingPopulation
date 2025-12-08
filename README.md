# ml_project_AgeDependencyRatioOfWorkingPopulation
# Age Dependency Ratio of Working Population: Analysis & Prediction

## Overview
This project analyzes and predicts the age dependency ratio of the working population across different countries using time series data and machine learning. The workflow follows the CRISP-DM process: Exploratory Data Analysis (EDA), data cleaning, model selection, training, evaluation, and scenario-based prediction.

## Table of Contents
*   Project Structure
*   Data
*   Dependencies
*   Exploratory Data Analysis
*   Data Cleaning
*   Modeling
*   Evaluation
*   Results
*   References

## Project Structure
    .
    ├── AgeDependencyRatioOfWorkingPopulation.py
    ├── AgeDependencyRatioOfWorkingPopulation.csv
    ├── README.md

## Data
*   **Source:** (https://databank.worldbank.org/databases)
*   **Features:** Country, Yearly Age Dependency Ratios (wide format, time series)
*   **Target:** Most recent year’s dependency ratio

## Dependencies
*   pandas
*   numpy
*   scikit-learn
*   matplotlib
*   seaborn
*   plotly
*   statsmodels

## Exploratory Data Analysis
*   Distribution plots and histograms to understand data skewness and spread
*   Correlation heatmaps and trend lines for selected countries
*   Outlier and stationarity checks
*   Summary statistics and missing value analysis

## Data Cleaning
*   Dropped rows with all missing values
*   Handled missing target values for modeling
*   Outlier handling as described in the notebook/script

## Modeling
*   Used Random Forest Regressor for prediction
*   Features: Previous years’ ratios
*   Target: Most recent year’s ratio
*   Model selection rationale: Random Forest is robust to nonlinearity and missing data

## Evaluation
*   Metrics: RMSE, MAE, R²
*   Visualizations: Actual vs Predicted plots, Feature importance

## Results
*   Model achieved RMSE = 1.32, MAE = 0.94, and R² = 0.99, showing excellent predictive performance compared to the baseline RMSE of 16.59.
*   The model explains 99% of the variance, indicating a strong fit.
*   Key insight: Predictions are highly accurate, with very low error compared to baseline.

## Blog post
* https://medium.com/@chukka.kirankumar111/age-dependency-ratio-a-machine-learning-case-study-86db5ed5e8ac
