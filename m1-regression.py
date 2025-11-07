import pandas as pd
import numpy as np
df = pd.read_csv("datasets/cleaned_traffic_accidents(in).csv")

# Assume 'crash_severity_score' is the target variable
y = df['PC9']

# Features: Drop the target column to keep only input variables
X = df.drop(columns=['PC9'])

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)


y_pred = rf_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f'MSE: {mse:.4f}, R² Score: {r2:.4f}')