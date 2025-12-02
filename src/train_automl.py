import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from flaml import AutoML
from sklearn.metrics import classification_report
import joblib

def train_automl():
    # Load data
    print("Loading data...")
    df = pd.read_csv('data_subset.csv')
    
    # Handle missing values
    df = df.fillna('')
    
    # Define features and target
    # Combine text and categorical features into a single dataframe
    feature_cols = ['item_desc', 'dept_name', 'class_name', 'sub_name', 'material']
    target = 'duty_code'
    
    X = df[feature_cols]
    y = df[target]
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Initialize AutoML
    automl = AutoML()
    
    # Settings
    settings = {
        "time_budget": 60,  # Total time limit in seconds
        "metric": 'accuracy', 
        "task": 'classification',
        "log_file_name": 'automl.log',
        "seed": 42,
    }
    
    # Train
    print("Starting AutoML training...")
    automl.fit(X_train=X_train, y_train=y_train, **settings)
    
    # Best model
    print('Best ML leaner:', automl.best_estimator)
    print('Best hyperparmeter config:', automl.best_config)
    print('Best accuracy on validation data: {0:.4g}'.format(1-automl.best_loss))
    print('Training duration of best run: {0:.4g} s'.format(automl.best_config_train_time))
    
    # Evaluate
    print("Evaluating model...")
    y_pred = automl.predict(X_test)
    print(classification_report(y_test, y_pred))
    
    # Top-K Accuracy
    if hasattr(automl, "predict_proba"):
        probs = automl.predict_proba(X_test)
        # Get top 3 predictions
        top_k = 3
        # Handle case where probs might not cover all classes if test set has fewer classes than train
        # FLAML's predict_proba returns probabilities for classes in automl.classes_
        
        top_k_preds = np.argsort(probs, axis=1)[:, -top_k:]
        classes = automl.classes_
        
        correct_top_k = 0
        for i, label in enumerate(y_test):
            if label in classes:
                true_idx = np.where(classes == label)[0][0]
                if true_idx in top_k_preds[i]:
                    correct_top_k += 1
            else:
                pass
        
        print(f"Top-{top_k} Accuracy: {correct_top_k / len(y_test):.2f}")

    # Save model
    print("Saving model...")
    joblib.dump(automl, 'automl_model.pkl')
    print("Done.")

if __name__ == "__main__":
    train_automl()
