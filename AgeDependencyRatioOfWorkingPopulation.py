#!/usr/bin/env python
# coding: utf-8

# In[ ]:


#!pip install statsmodels # if not avialble uncomment and install


# In[9]:


# Dependencies if import is not working install before requried packages.
import pandas as pd # to work on dataframes
import numpy as np # to work on numerical data & calculations

from sklearn.model_selection import train_test_split # to split the data for train&test purpose
from sklearn.ensemble import RandomForestRegressor # Random forest prebuild model function
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score # prebuild caluculation methods
from sklearn.preprocessing import StandardScaler # standardizes features by removing the mean and scaling to unit variance (mean = 0, std = 1)
from statsmodels.tsa.stattools import adfuller # performs the Augmented Dickey-Fuller test to check if a time series is stationary

# to draw plots
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.figure_factory as ff

from IPython.display import display


# In[4]:


# Exploratory Data Analysis


# In[31]:


# loading data to dataframe
df = pd.read_csv("AgeDependencyRatioOfWorkingPopulation.csv")

# 
print("size of data: ", df.size, "\nshape of the data: ", df.shape, "\nColumns ", df.columns)


# In[33]:


# print("\ndtypes : ", df.dtypes)
# df.head(2)


# In[34]:


# Convert all columns containing 'YR' to numeric
for col in df.columns:
    if 'YR' in col:
        df[col] = pd.to_numeric(df[col], errors='coerce')

# renaming column names for easyness
df.rename(columns=lambda col: col[:4] if '[YR' in col else col, inplace=True)

# Check data types
# print(df.dtypes)


# In[35]:


# Count missing values for each column
missing_count = df.isnull().sum()
missing_percent = (missing_count / len(df)) * 100

# 2. Create a summary table
missing_df = pd.DataFrame({
    'Missing Count': missing_count,
    'Missing %': missing_percent
}).sort_values(by='Missing %', ascending=False)

print("Missing Values Summary:")
display(missing_df)


# In[ ]:


# Distribution plots and histograms to understand data skewness and spread


# In[ ]:





# In[28]:


# Correlation heatmaps and trend lines for selected countries
numeric_df = df._get_numeric_data()
corr_matrix = numeric_df.corr()

# Plot heatmap
plt.figure(figsize=(16, 8))
sns.heatmap(corr_matrix, annot=True, cmap='viridis', fmt=".2f")
plt.title('Correlation Heatmap of Years')
plt.show()


# In[30]:


# 3. Distribution plots
selected_years = ['2000', '2005', '2009']
fig = px.histogram(df[selected_years].melt(), x='value', color='variable',
                   title='Distribution of Selected Years')
fig.show()


# In[42]:


# Summary statistics and missing value analysis
# df.describe() # to check statistics of the data
df


# In[37]:


# Outlier detection # it's checking at columns level, so not useful for our work
for col in numeric_df.columns:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df.index[(df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)]
    if len(outliers) > 0:
        print(f"{col}: {list(outliers)}")


# In[43]:


# required row lovel outlier findings as we are forecasting using wide range data.
# Keep only numeric columns
numeric_df = df.select_dtypes(include='number')

# Compute row-wise mean and std
row_mean = numeric_df.mean(axis=1)
row_std = numeric_df.std(axis=1, ddof=0).replace(0, np.nan)

# Compute z-scores for each cell
z_scores = numeric_df.sub(row_mean, axis=0).div(row_std, axis=0)

# Flag outliers (absolute z-score > threshold)
threshold = 3.0
outlier_mask = z_scores.abs() > threshold

# Get outlier positions
outlier_cells = [(idx, col) for idx in outlier_mask.index for col in outlier_mask.columns if outlier_mask.loc[idx, col]]

# Print summary
print("Total outlier cells:", outlier_mask.values.sum())
print("Outlier cells (row, column):", outlier_cells)

# Optional: per-row summary
row_outliers = {idx: outlier_mask.columns[outlier_mask.loc[idx]].tolist()
                for idx in outlier_mask.index if outlier_mask.loc[idx].any()}
print("Per-row outlier columns:", row_outliers)


# In[47]:


# Scaling
scaler = StandardScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(numeric_df), index=numeric_df.index, columns=numeric_df.columns)
df_scaled


# In[50]:


df.columns


# In[55]:


import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller

# 1) Identify year columns (strings like '1960', '2001' or ints)
def is_year_col(col):
    # Accept integer years or string of digits of reasonable year length
    return (isinstance(col, int)) or (isinstance(col, str) and col.isdigit() and 3 <= len(col) <= 4)

year_cols = [col for col in df.columns if is_year_col(col)]

# Safety: if there are no year columns found
if not year_cols:
    raise ValueError("No year columns detected. Ensure your year columns are named like '1960', '1961', ... or as integers.")

# 2) Remove rows where all year columns are NaN
df_1 = df.dropna(subset=year_cols, how='all').copy()

# 3) Set index to 'Country Name' (must exist)
if 'Country Name' not in df_1.columns:
    raise KeyError("'Country Name' column not found in the DataFrame.")
df_1.set_index('Country Name', inplace=True)

print("Rows after removing empty countries:", df_1.shape)

# 4) Ensure year columns are sorted by time and are numeric
# If year columns are strings, sort numerically
sorted_year_cols = sorted(year_cols, key=lambda x: int(x) if isinstance(x, str) and x.isdigit() else int(x))

# Convert to numeric (coerce errors to NaN)
for c in sorted_year_cols:
    df_1[c] = pd.to_numeric(df_1[c], errors='coerce')

# 5) Stationarity check per country using ADF (Augmented Dickey-Fuller)
results = []

for country in df_1.index:
    series = df_1.loc[country, sorted_year_cols].dropna().astype(float)

    # ADF requires sufficient observations (> max(lag, 0) + 1); generally at least ~10-12 points is reasonable
    if len(series) < 10:
        results.append({
            "Country": country,
            "Status": "Skipped (insufficient data)",
            "Length": len(series),
            "ADF": np.nan,
            "p-value": np.nan
        })
        continue

    # If series is constant, ADF will fail; check variance
    if series.std(ddof=0) == 0:
        results.append({
            "Country": country,
            "Status": "Skipped (constant series)",
            "Length": len(series),
            "ADF": np.nan,
            "p-value": np.nan
        })
        continue

    try:
        adf_stat, p_value, usedlag, nobs, crit_vals, icbest = adfuller(series.values, autolag='AIC')
        results.append({
            "Country": country,
            "Status": "OK",
            "Length": len(series),
            "ADF": adf_stat,
            "p-value": p_value,
            "Used Lag": usedlag,
            "N Obs": nobs,
            "1% crit": crit_vals.get('1%'),
            "5% crit": crit_vals.get('5%'),
            "10% crit": crit_vals.get('10%')
        })
    except Exception as e:
        results.append({
            "Country": country,
            "Status": f"Error: {e}",
            "Length": len(series),
            "ADF": np.nan,
            "p-value": np.nan
        })

# 6) Present results
res_df = pd.DataFrame(results).set_index("Country").sort_index()
print(res_df.head(20))  # show first 20 countries

# Example: list countries with stationary series at 5% level (p-value < 0.05)
stationary_countries = res_df.index[res_df["p-value"] < 0.05].tolist()
print("\nCountries with stationary series at 5% significance:", stationary_countries)


# In[57]:


# After creating res_df
# Round numeric columns to 2 decimals
numeric_cols = ["ADF", "p-value", "Used Lag", "N Obs", "1% crit", "5% crit", "10% crit"]
for col in numeric_cols:
    if col in res_df.columns:
        res_df[col] = res_df[col].round(2)

# Display first 20 rows
res_df


# In[65]:


import numpy as np
import matplotlib.pyplot as plt

# Flatten numeric values from your DataFrame
values = df.select_dtypes(include='number').to_numpy().flatten()
values = values[~np.isnan(values)]  # remove NaNs

# Compute mean and std
mean_val = np.mean(values)
std_val = np.std(values)

# Plot histogram
plt.figure(figsize=(8, 5))
plt.hist(values, bins=30, density=True, alpha=0.6, color='skyblue', label='Data Histogram')

# Overlay normal curve
x = np.linspace(values.min(), values.max(), 300)
normal_curve = (1 / (std_val * np.sqrt(2 * np.pi))) * np.exp(-0.5 * ((x - mean_val) / std_val) ** 2)
plt.plot(x, normal_curve, 'r-', linewidth=2, label='Normal Curve')

# Labels and title
plt.title(f'Distribution with Bell Curve\nMean={mean_val:.2f}, Std={std_val:.2f}')
plt.xlabel('Value')
plt.ylabel('Density')
plt.legend()
plt.show()


# In[ ]:


# Data Cleaning


# In[66]:


# dropping unnessary column and keeping only required

df.drop(['Country Name', 'Series Name', 'Series Code'], axis=1, inplace=True)
df.set_index('Country Code', inplace=True)


# In[72]:


# Dropped rows with all missing values
# Drop rows where all columns are NaN
print("Shape before dropping completely empty rows:", df.shape)
df = df.dropna(how='all')
print("Shape after dropping completely empty rows:", df.shape)

# drop rows where complete numerical values are nulls
# Identify year columns (strings like '1960', '2001' or ints)
def is_year_col(col):
    # Accept integer years or string of digits of reasonable year length
    return (isinstance(col, int)) or (isinstance(col, str) and col.isdigit() and 3 <= len(col) <= 4)

year_cols = [col for col in df.columns if is_year_col(col)]

print("Shape before dropping numeric empty rows:", df.shape)
# drop rows where all year columns are NaN
df = df.dropna(subset=year_cols, how='all')
print("Shape after dropping numeric empty rows:", df.shape)


# In[78]:


# Features: all years except the last one
X = df.iloc[:, :-1]  # e.g., 2000-2019
y = df.iloc[:, -1]   # e.g., 2020 as target

# Combine X and y to drop rows where y is NaN
data = pd.concat([X, y], axis=1)
data = data.dropna(subset=[y.name])  # Drop rows where target is NaN

# Split again
X = data.drop('2016', axis=1)
y = data['2016']


# In[80]:


# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Modeling
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


# In[81]:


# Predictions
y_pred = model.predict(X_test)


# In[ ]:


# Evaluation


# In[86]:


# Baseline RMSE
baseline_pred = [y_train.mean()] * len(y_test)
baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_pred))
print(f"Baseline RMSE: {baseline_rmse:.4f}")

rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R² Score: {r2:.4f}")


# In[84]:


# -----------------------------
# 4. Graphs
# -----------------------------

# Scatter Plot: Actual vs Predicted
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, color='blue', alpha=0.7)
plt.plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], color='red', linestyle='--')
plt.xlabel('Actual')
plt.ylabel('Predicted')
plt.title('Actual vs Predicted')
plt.show()

# Line Plot: Compare Actual and Predicted
plt.figure(figsize=(8, 5))
plt.plot(range(len(y_test)), y_test.values, label='Actual', marker='o')
plt.plot(range(len(y_test)), y_pred, label='Predicted', marker='x')
plt.xlabel('Sample Index')
plt.ylabel('Value')
plt.title('Actual vs Predicted Over Samples')
plt.legend()
plt.show()

# Feature Importance Bar Chart
importances = model.feature_importances_
plt.figure(figsize=(8, 5))
plt.bar(X.columns, importances)
plt.xticks(rotation=45)
plt.title('Feature Importance')
plt.ylabel('Importance')
plt.show()


# In[85]:


import pandas as pd
import plotly.express as px

# Assuming y_test is a pandas Series with country codes as index
# and y_pred is a NumPy array from model.predict()

# Convert y_pred to a Series with the same index as y_test
y_pred_series = pd.Series(y_pred, index=y_test.index)

# Combine into a DataFrame for plotting
df_compare = pd.DataFrame({
    'Country': y_test.index,
    'Actual': y_test.values,
    'Predicted': y_pred_series.values
})

# 1. Bar chart comparing Actual vs Predicted per country
fig1 = px.bar(df_compare, x='Country', y=['Actual', 'Predicted'],
              barmode='group', title='Actual vs Predicted by Country')
fig1.show()

# 2. Sorted bar chart by Actual values
df_sorted = df_compare.sort_values('Actual', ascending=False)
fig2 = px.bar(df_sorted, x='Country', y=['Actual', 'Predicted'],
              barmode='group', title='Actual vs Predicted by Country (Sorted by Actual)')
fig2.show()

