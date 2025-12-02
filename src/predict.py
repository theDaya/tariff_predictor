import pandas as pd
import joblib

def predict():
    # Load model
    print("Loading model...")
    pipeline = joblib.load('model.pkl')
    
    # Sample data for prediction (similar to training data but manually constructed to test pipeline)
    sample_data = [
        {
            'item_desc': 'BLACK OVERSIZED SUNGLASS',
            'dept_name': 'Fashion Accessories',
            'class_name': 'Sunglasses',
            'sub_name': 'Wrap/Full Frame',
            'material': 'Plastic'
        },
        {
            'item_desc': 'TAN WOVEN WALLET',
            'dept_name': 'L.T.D L Accessories',
            'class_name': 'Wallets',
            'sub_name': 'Wallets',
            'material': 'Pu'
        }
    ]
    
    df_sample = pd.DataFrame(sample_data)
    
    # Ensure all expected columns are present (even if empty, though pipeline handles it)
    # The pipeline expects specific columns, so we must provide them.
    # Based on training script: item_desc, dept_name, class_name, sub_name, material
    
    print("Predicting...")
    predictions = pipeline.predict(df_sample)
    
    for i, pred in enumerate(predictions):
        print(f"Item: {sample_data[i]['item_desc']}")
        print(f"Predicted Duty Code: {pred}")
        print("-" * 20)

if __name__ == "__main__":
    predict()
