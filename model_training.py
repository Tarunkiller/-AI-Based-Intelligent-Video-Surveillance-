import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, accuracy_score
import xgboost as xgb
import joblib

def main():
    # Load dataset
    print("Loading dataset...")
    df = pd.read_csv('pose_dataset.csv')
    
    # Drop rows with missing values (failed landmark extractions)
    df = df.dropna()
    print(f"Loaded {len(df)} frames after dropping NaNs.")
    
    # Features and labels
    X = df.drop('label', axis=1)
    y = df['label']
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # Save the label encoder classes to use during inference
    joblib.dump(le, 'label_encoder.pkl')
    print(f"Classes mapped: {dict(zip(le.classes_, range(len(le.classes_))))}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded)
    
    print("Training XGBoost classifier...")
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=42,
        eval_metric='mlogloss',
        use_label_encoder=False
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=le.classes_))
    
    # Save the model
    joblib.dump(model, 'activity_xgboost_model.pkl')
    print("Model saved to activity_xgboost_model.pkl")

if __name__ == '__main__':
    main()
