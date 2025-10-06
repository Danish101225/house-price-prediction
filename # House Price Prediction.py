# House Price Prediction using Machine Learning
# Author: danish sayyad

# 1. Import libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 2. Load the dataset automatically from OpenML
from sklearn.datasets import fetch_openml

housing = fetch_openml(name="house_prices", as_frame=True)
df = housing.frame  # dataset in a pandas DataFrame

print("Dataset shape:", df.shape)
print("First 5 rows:\n", df.head())

# 3. Check missing values
print("\nMissing values (top 10 columns):")
print(df.isnull().sum().sort_values(ascending=False).head(10))

# 4. Handle missing values
num_cols = df.select_dtypes(include=['float64','int64']).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

cat_cols = df.select_dtypes(include=['object']).columns
df[cat_cols] = df[cat_cols].fillna('None')

# 5. Convert categorical features to numeric (one-hot encoding)
df = pd.get_dummies(df, drop_first=True)

# 6. Split data into features (X) and target (y)
X = df.drop('SalePrice', axis=1)
y = np.log(df['SalePrice'])  # log transform to reduce skew

# 7. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 8. Train models
# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)

# Random Forest
rf = RandomForestRegressor(random_state=42)
rf.fit(X_train, y_train)

# 9. Function to evaluate models
def evaluate(model):
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    return mae, rmse, r2

# 10. Evaluate both models
mae_lr, rmse_lr, r2_lr = evaluate(lr)
mae_rf, rmse_rf, r2_rf = evaluate(rf)

print("\nModel Performance:")
print(f"Linear Regression:  MAE={mae_lr:.4f}, RMSE={rmse_lr:.4f}, R²={r2_lr:.4f}")
print(f"Random Forest:      MAE={mae_rf:.4f}, RMSE={rmse_rf:.4f}, R²={r2_rf:.4f}")

# 11. Predict actual prices from Random Forest
log_preds = rf.predict(X_test)
price_preds = np.exp(log_preds)  # convert log price back to normal

print("\nFirst 5 predicted prices:", price_preds[:5])

# 12. Plot actual vs predicted prices
plt.scatter(np.exp(y_test), price_preds)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.show()
