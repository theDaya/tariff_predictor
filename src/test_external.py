import pandas as pd
import joblib

def test_external():
    print("Loading model...")
    pipeline = joblib.load('model.pkl')
    
    print("Loading external data...")
    df = pd.read_csv('external_test.csv')
    
    # Preprocessing for prediction (ensure columns match training)
    # The pipeline expects: item_desc, dept_name, class_name, sub_name, material
    
    print("Predicting...")
    predictions = pipeline.predict(df)
    
    # Get probabilities
    probs = pipeline.predict_proba(df)
    classes = pipeline.classes_
    
    for i, row in df.iterrows():
        pred = predictions[i]
        expected = row['expected_code']
        
        # Get top 3
        top_3_indices = probs[i].argsort()[-3:][::-1]
        top_3 = [(classes[idx], probs[i][idx]) for idx in top_3_indices]
        
        print(f"Item: {row['item_desc']}")
        print(f"  Predicted: {pred}")
        print(f"  Expected (Approx): {expected}")
        print(f"  Top 3: {top_3}")
        print("-" * 20)

if __name__ == "__main__":
    test_external()
