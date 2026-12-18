# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
   accuracy_score,
   confusion_matrix,
   classification_report,
   roc_auc_score,
   RocCurveDisplay,ConfusionMatrixDisplay
)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ==========================================
# 2. LOAD AND EXPLORE THE DATASET
# ==========================================
# Load the customer churn dataset
df = pd.read_csv("customer_churn_logistic_regression.csv")


print("--- Dataset Overview ---")
print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns\n")


print("--- Target Class Distribution (Churn) ---")
# Check class balance to see if we face a class imbalance problem
print(df["churn"].value_counts(normalize=True) * 100)
print("\n", df["churn"].value_counts())


# ==========================================
# 3. FEATURE SELECTION & TARGET ENCODING
# ==========================================
# Separate features (X) and target variable (y)
X = df.drop(columns=["churn"])


# Map target labels ('No': 0, 'Yes': 1) for binary classification
y = df["churn"].map({"No": 0, "Yes": 1})


# Define column groups for preprocessing
numeric_col = ["tenure_months", "monthly_charges", "support_calls_last_3_months"]
cat_col = ["contract_type", "internet_service", "payment_method"]


# ==========================================
# 4. BUILD PREPROCESSING & ML PIPELINE
# ==========================================
# ColumnTransformer applies specific transformations to respective columns
pre_processor = ColumnTransformer(
   transformers=[
       ("num", StandardScaler(), numeric_col),
       ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_col)
   ]
)


# Combine preprocessing and the Logistic Regression classifier into a single Pipeline
# This prevents data leakage during cross-validation/scaling and simplifies inference.
model = Pipeline(
   steps=[
       ("preprocessor", pre_processor),
       ("classifier", LogisticRegression(max_iter=1000, random_state=42))
   ]
)


# ==========================================
# 5. TRAIN-TEST SPLIT
# ==========================================
# Stratify by 'y' to maintain the same proportion of churned customers in train and test sets
X_train, X_test, y_train, y_test = train_test_split(
   X, y, test_size=0.20, random_state=42, stratify=y
)


print(f"\nTraining set shape: {X_train.shape}")
print(f"Testing set shape: {X_test.shape}")


# ==========================================
# 6. MODEL TRAINING
# ==========================================
print("\nTraining the Logistic Regression model...")
model.fit(X_train, y_train)
print("Training completed successfully!")


# ==========================================
# 7. MODEL EVALUATION & METRICS
# ==========================================
# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1] # Probability of churn (class 1)


# Evaluation Metrics
roc_auc = roc_auc_score(y_test, y_prob)
print(f"\n--- Model Performance ---")
print(f"ROC-AUC Score: {roc_auc:.4f}")


print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))


# Plotting the ROC Curve
plt.figure(figsize=(8, 6))
RocCurveDisplay.from_estimator(model, X_test, y_test)
plt.title("Receiver Operating Characteristic (ROC) Curve - Churn Prediction")
plt.grid(True, linestyle="--", alpha=0.6)
plt.show()


# ==========================================
# 8. INFERENCE ON NEW CUSTOMERS
# ==========================================
# Create sample data for new customers to test real-time scoring
new_customer = pd.DataFrame([
   {
       "tenure_months": 4,
       "monthly_charges": 90.00,
       "contract_type": "Month-to-month",
       "support_calls_last_3_months": 4,
       "internet_service": "fiber optic",
       "payment_method": "Electronic check"
   },
   {
       "tenure_months": 15,
       "monthly_charges": 62.00,
       "contract_type": "One year",
       "support_calls_last_3_months": 1,
       "internet_service": "No",
       "payment_method": "Bank transfer"
   },
   {
       "tenure_months": 52,
       "monthly_charges": 200.00,
       "contract_type": "One year",
       "support_calls_last_3_months": 0,
       "internet_service": "No",
       "payment_method": "Bank transfer"
   }
])


# Predict for the 3rd new customer index [2]
predic_new_cust = model.predict(new_customer)[2]
predic_prob_new_cust = model.predict_proba(new_customer)[2][1]


print("\n--- New Customer Batch Inference ---")
print(f"Prediction for Customer #3 (0 = No Churn, 1 = Churn): {predic_new_cust}")
print(f"Churn Probability for Customer #3: {predic_prob_new_cust * 100:.2f}%")
cm=confusion_matrix(y_test,y_pred)
print(cm)
ConfusionMatrixDisplay(confusion_matrix=cm,display_labels=["No Churn","Churn"]).plot(cmap="Blues")
plt.show()


#cross validation
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
cv_score=cross_val_score(model,X_train,y_train,cv=cv,scoring="roc_auc")
print(cv_score)




