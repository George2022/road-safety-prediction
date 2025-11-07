#linear_regression_model

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score


df = pd.read_csv("datasets/cleaned_traffic_accidents(in).csv")

X = df.drop(columns=['PC9'])  #PC9 = crash_severity_score
y = df['PC9']
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#Train Linear Regression Model
model = LinearRegression()
model.fit(X_train, y_train)

#Predict and Evaluat
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("=== Model Evaluation ===")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R² Score: {r2:.4f}")
