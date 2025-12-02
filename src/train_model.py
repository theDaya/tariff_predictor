import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

def train():
    # Load data
    print("Loading data...")
    df = pd.read_csv('data_subset.csv')
    
    # Handle missing values
    df = df.fillna('')
    
    # Define features and target
    text_features = 'item_desc'
    categorical_features = ['dept_name', 'class_name', 'sub_name', 'material']
    target = 'duty_code'
    
    X = df[[text_features] + categorical_features]
    y = df[target]
    
    # Preprocessing
    print("Preprocessing...")
    preprocessor = ColumnTransformer(
        transformers=[
            ('text', TfidfVectorizer(stop_words='english', ngram_range=(1, 2), max_features=5000), text_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ]
    )
    
    # Model pipeline with hyperparameter tuning
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', RandomForestClassifier(class_weight='balanced', random_state=42))
    ])
    
    # Parameter grid for RandomizedSearchCV
    param_grid = {
        'classifier__n_estimators': [100, 200, 300],
        'classifier__max_depth': [None, 10, 20, 30],
        'classifier__min_samples_split': [2, 5, 10],
        'classifier__min_samples_leaf': [1, 2, 4]
    }
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train with RandomizedSearchCV
    print("Training and tuning model...")
    search = RandomizedSearchCV(pipeline, param_grid, n_iter=10, cv=3, verbose=1, random_state=42, n_jobs=-1)
    search.fit(X_train, y_train)
    
    best_model = search.best_estimator_
    print(f"Best parameters: {search.best_params_}")
    
    # Evaluate
    print("Evaluating model...")
    y_pred = best_model.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    # Top-K Accuracy
    if hasattr(best_model, "predict_proba"):
        probs = best_model.predict_proba(X_test)
        # Get top 3 predictions
        top_k = 3
        top_k_preds = np.argsort(probs, axis=1)[:, -top_k:]
        # Check if true label index is in top_k_preds
        classes = best_model.classes_
        
        correct_top_k = 0
        for i, label in enumerate(y_test):
            if label in classes:
                true_idx = np.where(classes == label)[0][0]
                if true_idx in top_k_preds[i]:
                    correct_top_k += 1
            else:
                # If label was not seen in training, prediction is definitely wrong (or at least not in top k of known classes)
                pass
        
        print(f"Top-{top_k} Accuracy: {correct_top_k / len(y_test):.2f}")

    # Save model
    print("Saving model...")
    joblib.dump(best_model, 'model.pkl')
    print("Done.")

if __name__ == "__main__":
    train()
