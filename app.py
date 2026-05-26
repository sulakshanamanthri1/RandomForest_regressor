import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Random Forest Regressor",
    layout="wide"
)

# ---------------- CSS ---------------- #

def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ---------------- TITLE ---------------- #

st.title("Random Forest Regressor - Tips Dataset")

# ---------------- LOAD DATA ---------------- #

@st.cache_data
def load_data():
    return pd.read_csv("data/cleaned_tips.csv")

df = load_data()

st.subheader("Dataset Preview")
st.dataframe(df.head())

# ---------------- EDA ---------------- #

st.subheader("Exploratory Data Analysis")

numeric_df = df.select_dtypes(include=np.number)

# Correlation heatmap
st.write("### Correlation Heatmap")

fig1, ax1 = plt.subplots(figsize=(8,5))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm", ax=ax1)
st.pyplot(fig1)

# Distribution
st.write("### Distribution of Total Bill")

fig2, ax2 = plt.subplots()
sns.histplot(df["total_bill"], kde=True, ax=ax2)
st.pyplot(fig2)

# Scatter
st.write("### Total Bill vs Tip")

fig3, ax3 = plt.subplots()
sns.scatterplot(x=df["tip"], y=df["total_bill"], ax=ax3)
st.pyplot(fig3)

# ---------------- FEATURES ---------------- #

X = df.drop("total_bill", axis=1)
y = df["total_bill"]

# ---------------- SPLIT ---------------- #

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- MODEL ---------------- #

model = RandomForestRegressor(random_state=42)

# ---------------- HYPERPARAMETERS ---------------- #

param_grid = {
    "n_estimators": [50, 100, 200],
    "max_depth": [3, 5, 10, None],
    "min_samples_split": [2, 5, 10]
}

grid_search = GridSearchCV(
    model,
    param_grid,
    cv=5,
    scoring="r2",
    n_jobs=-1
)

with st.spinner("Training Random Forest..."):
    grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

# ---------------- PREDICTIONS ---------------- #

y_pred = best_model.predict(X_test)

# ---------------- METRICS ---------------- #

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# ---------------- RESULTS ---------------- #

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("MSE", round(mse, 2))

with col2:
    st.metric("RMSE", round(rmse, 2))

with col3:
    st.metric("R2 Score", round(r2, 2))

# ---------------- BEST PARAMETERS ---------------- #

st.subheader("Best Hyperparameters")

st.json(grid_search.best_params_)

# ---------------- ACTUAL VS PREDICTED ---------------- #

st.subheader("Actual vs Predicted")

fig4, ax4 = plt.subplots()
ax4.scatter(y_test, y_pred)
ax4.set_xlabel("Actual")
ax4.set_ylabel("Predicted")
st.pyplot(fig4)

# ---------------- SAMPLE PREDICTION ---------------- #

st.subheader("Sample Prediction")

idx = st.slider("Select Row", 0, len(X_test)-1, 0)

sample = X_test.iloc[idx].values.reshape(1, -1)

pred = best_model.predict(sample)

st.success(f"Predicted Total Bill: ${pred[0]:.2f}")

st.write("### Sample Features")
st.dataframe(X_test.iloc[[idx]])