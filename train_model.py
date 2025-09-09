# train_model.py
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, roc_auc_score
import joblib

DATA_PATH = "varicose_dataset.csv"  # replace with real dataset path

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df

def build_and_train(df):
    # -------------------------
    # Ensure categorical features match app
    # -------------------------
    yes_no_cols = ['pregnancy_history','family_history','smoking','ultrasound_reflux']
    for col in yes_no_cols:
        df[col] = df[col].map(lambda x: 'Yes' if str(x).strip().lower() in ['yes','y','1'] else 'No')

    df['sex'] = df['sex'].map(lambda x: 'M' if str(x).strip().lower() in ['m','male'] else 'F')
    df['ceap'] = df['ceap'].astype(str)
    df['symptom_severity'] = df['symptom_severity'].astype(float)

    # -------------------------
    # Features and target
    # -------------------------
    X = df.drop(columns=['needs_treatment'])
    y = df['needs_treatment']

    numeric_features = ['age','bmi','standing_hours','symptom_severity']
    categorical_features = ['sex','pregnancy_history','family_history','smoking','ultrasound_reflux','ceap']

    # -------------------------
    # Preprocessing pipeline
    # -------------------------
    preprocessor = ColumnTransformer(transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(drop='if_binary', handle_unknown='ignore'), categorical_features)
    ])

    clf = Pipeline(steps=[
        ('prep', preprocessor),
        ('rf', RandomForestClassifier(n_estimators=150, random_state=42))
    ])

    # -------------------------
    # Train-test split
    # -------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, stratify=y, test_size=0.2, random_state=42
    )

    # Fit model
    clf.fit(X_train, y_train)

    # Evaluate
    preds = clf.predict(X_test)
    probs = clf.predict_proba(X_test)[:,1]

    print("Classification report:\n", classification_report(y_test, preds))
    print("ROC AUC:", roc_auc_score(y_test, probs))

    # Save pipeline
    joblib.dump(clf, "varicose_pipeline.pkl")
    print("Saved model to varicose_pipeline.pkl")
    return clf

if __name__ == "__main__":
    df = load_data()
    build_and_train(df)
