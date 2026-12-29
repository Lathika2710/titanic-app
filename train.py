"""Train the Titanic survival model and save it as model.joblib."""
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

FEATURES = ["pclass", "sex", "age", "fare"]

data = pd.read_csv("titanic.csv")
X_train, X_test, y_train, y_test = train_test_split(
    data[FEATURES], data["survived"], test_size=0.2,
    random_state=42, stratify=data["survived"])

# Preprocessing lives inside the model, so the app can pass raw values.
prepare = ColumnTransformer([
    ("sex", OneHotEncoder(drop="if_binary"), ["sex"]),
    ("numbers", SimpleImputer(strategy="median"), ["pclass", "age", "fare"]),
])
model = Pipeline([("prepare", prepare),
                  ("classify", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)

print(f"Test accuracy: {accuracy_score(y_test, model.predict(X_test)):.1%}")
joblib.dump(model, "model.joblib")
