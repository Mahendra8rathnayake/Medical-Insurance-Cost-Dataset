# 📊 Insurance Charges Prediction (Streamlit App)

This Streamlit app compares **Linear Regression** vs **Random Forest Regressor** on the Insurance dataset.  

---

## Full Code

```python
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# --------------------
# 1. Load Data
# --------------------
st.title("📊 Insurance Charges Prediction")
st.write("Compare **Linear Regression** vs **Random Forest Regressor** on the Insurance dataset.")

df = pd.read_csv("insurance.csv")
st.subheader("Dataset Preview")
st.dataframe(df.head())

# --------------------
# 2. Data Info
# --------------------
st.subheader("Dataset Info")
st.write("Shape:", df.shape)
st.write(df.describe())

# --------------------
# 3. Preprocessing
# --------------------
st.subheader("Preprocessing")

# One-hot encoding
df_encoded = pd.get_dummies(df, drop_first=True)

X = df_encoded.drop("charges", axis=1)
y = df_encoded["charges"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

st.write("Features after encoding:", list(X.columns))

# --------------------
# 4. Model Training
# --------------------
st.subheader("Model Training & Evaluation")

# Linear Regression
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

# Random Forest
rf = RandomForestRegressor(random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

# Metrics
results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "MSE": [
        mean_squared_error(y_test, y_pred_lr),
        mean_squared_error(y_test, y_pred_rf)
    ],
    "RMSE": [
        np.sqrt(mean_squared_error(y_test, y_pred_lr)),
        np.sqrt(mean_squared_error(y_test, y_pred_rf))
    ],
    "R² Score": [
        r2_score(y_test, y_pred_lr),
        r2_score(y_test, y_pred_rf)
    ]
})

st.write("### 📈 Performance Metrics")
st.dataframe(results)

# --------------------
# 5. Visual Evaluation
# --------------------
st.subheader("Visual Evaluation")

fig, ax = plt.subplots(1, 2, figsize=(14, 5))

# Actual vs Predicted (Linear Regression)
sns.scatterplot(x=y_test, y=y_pred_lr, ax=ax[0])
ax[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
ax[0].set_xlabel("Actual Charges")
ax[0].set_ylabel("Predicted Charges")
ax[0].set_title("Linear Regression")

# Actual vs Predicted (Random Forest)
sns.scatterplot(x=y_test, y=y_pred_rf, ax=ax[1])
ax[1].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
ax[1].set_xlabel("Actual Charges")
ax[1].set_ylabel("Predicted Charges")
ax[1].set_title("Random Forest")

st.pyplot(fig)

st.markdown("""
**Visual Explanation:**
- The **red dashed line** = perfect prediction.  
- Points close to the line → better predictions.  
- Random Forest usually captures **non-linearities** better, so its scatter is tighter.  
""")
