import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import pickle

# Load dataset
df = pd.read_csv("loan_approval_dataset.csv")

# 🔥 Clean column names (remove spaces)
df.columns = df.columns.str.strip()

# 🔥 Clean values (remove spaces inside text)
df = df.apply(lambda x: x.astype(str).str.strip() if x.dtype == "object" else x)

# 🔥 Manual encoding (IMPORTANT)
df['education'] = df['education'].map({'Graduate':1, 'Not Graduate':0})
df['self_employed'] = df['self_employed'].map({'Yes':1, 'No':0})
df['loan_status'] = df['loan_status'].map({'Approved':1, 'Rejected':0})

# Fill missing values
df = df.ffill()

# Split features & target
X = df.drop("loan_status", axis=1)
y = df["loan_status"]

# Scale data
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# =========================
# 🔥 MODEL EVALUATION
# =========================

# Predictions
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)
print("\n📊 Model Accuracy:", accuracy * 100, "%")

# Confusion Matrix
print("\n📉 Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Classification Report
print("\n📋 Classification Report:")
print(classification_report(y_test, y_pred))

# =========================
# SAVE MODEL & SCALER
# =========================

pickle.dump(model, open("loan_model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("\n✅ Model trained and saved successfully!")