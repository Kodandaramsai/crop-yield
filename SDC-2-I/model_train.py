import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
df = pd.read_csv("crop_data.csv")
df = pd.get_dummies(df, columns=["crop"], drop_first=True)
X = df.drop(columns=["yield"])
y = df["yield"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
print("R² Score:", r2)
print("RMSE:", rmse)
joblib.dump({"model": model, "columns": X_train.columns.tolist()}, "rf_model.joblib")
print("Model trained and saved successfully!")