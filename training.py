import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder 
from sklearn.linear_model import Ridge
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import os
import pandas as pd
import firebase_admin
from firebase_admin import credentials, firestore

# --- Firebase init ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
key_path = os.path.join(BASE_DIR, "serviceAccountKey.json")

cred = credentials.Certificate(key_path)

if not firebase_admin._apps:
    firebase_admin.initialize_app(cred)

db = firestore.client()

# --- your dataset ---
data = pd.DataFrame({
    "age": [25, 45, 52, 35, 28],
    "bmi": [21.5, 29.2, 31.0, 24.8, 22.1],
    "bp": [110, 140, 155, 122, 115],
    "smoker": ["no", "yes", "yes", "no", "no"],
    "activity": ["high", "low", "low", "medium", "high"],
    "risk_level": ["low", "high", "high", "medium", "low"]
})

# convert dataframe → list of dicts
records = data.to_dict(orient="records")

# push each row into firestore
for row in records:
    db.collection("training_data").add(row)

print("✅ Training dataset uploaded to Firestore (training_data collection).")

X = data.drop("risk_level", axis=1)
y = data["risk_level"]

# Identify numeric and categorical columns
num_cols = ["age", "bmi", "bp"]
cat_cols = ["smoker", "activity"]

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ('cat', OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
])

clf = Pipeline(steps=[
    ("prep", preprocessor),
    ("model", LogisticRegression(max_iter=200))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

clf.fit(X_train, y_train)

y_pred = clf.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


joblib.dump(clf, "model.joblib", compress=3)
print("\n✅ Classification model saved as model.joblib")
