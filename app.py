
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, auc, confusion_matrix
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import matplotlib.pyplot as plt

st.set_page_config(page_title="Universal Bank Personal Loan AI Dashboard", layout="wide")

st.title("🏦 Universal Bank Personal Loan Intelligence Dashboard")

df = pd.read_csv("UniversalBank.csv")

st.header("1️⃣ Descriptive Analytics")
col1, col2 = st.columns(2)

with col1:
    fig = px.histogram(df, x="Income", color="Personal Loan", title="Income Distribution vs Loan Acceptance")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Higher income customers show a higher probability of accepting personal loans.")

with col2:
    fig2 = px.box(df, x="Education", y="Income", color="Personal Loan", title="Education vs Income vs Loan")
    st.plotly_chart(fig2, use_container_width=True)
    st.caption("Advanced education groups tend to have higher income and higher loan acceptance.")

st.header("2️⃣ Model Training")

X = df.drop(columns=["Personal Loan","ID"])
y = df["Personal Loan"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

models = {
"Decision Tree":DecisionTreeClassifier(),
"Random Forest":RandomForestClassifier(),
"Gradient Boosting":GradientBoostingClassifier()
}

results = []

for name,model in models.items():
    model.fit(X_train,y_train)
    pred = model.predict(X_test)

    results.append({
    "Model":name,
    "Accuracy":accuracy_score(y_test,pred),
    "Precision":precision_score(y_test,pred),
    "Recall":recall_score(y_test,pred),
    "F1":f1_score(y_test,pred)
    })

results_df = pd.DataFrame(results)
st.subheader("Model Performance Comparison")
st.dataframe(results_df)

st.header("3️⃣ ROC Curve Comparison")

plt.figure()

for name,model in models.items():
    probs = model.predict_proba(X_test)[:,1]
    fpr,tpr,_ = roc_curve(y_test,probs)
    roc_auc = auc(fpr,tpr)
    plt.plot(fpr,tpr,label=f"{name} (AUC={roc_auc:.2f})")

plt.plot([0,1],[0,1],'--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
st.pyplot(plt)

st.header("4️⃣ Confusion Matrix Example (Random Forest)")
rf = models["Random Forest"]
pred = rf.predict(X_test)
cm = confusion_matrix(y_test,pred)
st.write(cm)

st.header("5️⃣ Upload Test Dataset for Prediction")

file = st.file_uploader("Upload CSV without Personal Loan column")

if file:
    test = pd.read_csv(file)
    preds = rf.predict(test.drop(columns=["ID"], errors="ignore"))
    test["Predicted Personal Loan"] = preds
    st.dataframe(test)

    csv = test.to_csv(index=False).encode("utf-8")
    st.download_button("Download Predictions", csv, "loan_predictions.csv")
