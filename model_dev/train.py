from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
import joblib
import pandas as pd
# from data import water_potability_cleaned

def load_data(data_path: str) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    return df

df = load_data(r'C:\Users\wings\sevenwings_inc\landmark_projects\level1\project1_effluet_classifier\data\water_potability_cleaned.csv')
# df = load_data(r'data\water_potability_cleaned.csv')


def train_industrial_model(df: pd.DataFrame):
    # 1. Feature Selection (X) and Target (y)
    # Target is 'Potability' from the original dataset
    df.drop('Unnamed: 0', axis=1, inplace=True)
    X = df.drop('Potability', axis=1, errors='ignore') 
    y = df['Potability'] # 0 = Hazardous, 1 = Safe [cite: 237]

    # 2. Train/Test Split (Generalization check [cite: 139])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Normalization (Scaling )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # 4. Logistic Regression with L2 Regularization 
    # model = LogisticRegression(penalty='l2', C=1.0)
    model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
    model.fit(X_train_scaled, y_train)

    # 5. Enterprise Evaluation [cite: 98]
    predictions = model.predict(X_test_scaled)
    print(classification_report(y_test, predictions))
    print(f"ROC AUC Score: {roc_auc_score(y_test, model.predict_proba(X_test_scaled)[:, 1])}")

    # Save scaler and model as a Sevenwings Asset 
    joblib.dump(scaler, 'scaler.pkl') 
    joblib.dump(model, 'effluent_classifier.pkl')
    return model


model_build = train_industrial_model(df)
print(model_build)
