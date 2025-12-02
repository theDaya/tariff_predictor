from fastapi import FastAPI, Request, HTTPException
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import os

app = FastAPI()

# Setup templates
templates = Jinja2Templates(directory="src/templates")

# Load model
MODEL_PATH = 'model.pkl'
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None
    print("Warning: Model file not found.")

# Mock Database
MOCK_DB = {
    "1001": {
        "item_desc": "BLUE DENIM JACKET",
        "dept_name": "Ladieswear",
        "class_name": "Jackets",
        "sub_name": "Denim",
        "material": "Cotton"
    },
    "1002": {
        "item_desc": "RED LEATHER HANDBAG",
        "dept_name": "Accessories",
        "class_name": "Bags",
        "sub_name": "Handbags",
        "material": "Leather"
    },
    "1003": {
        "item_desc": "SILK SCARF PRINTED",
        "dept_name": "Accessories",
        "class_name": "Scarves",
        "sub_name": "Silk",
        "material": "Silk"
    },
    "1004": {
        "item_desc": "COTTON T-SHIRT WHITE",
        "dept_name": "Menswear",
        "class_name": "Tops",
        "sub_name": "T-Shirts",
        "material": "Cotton"
    }
}

class ItemAttributes(BaseModel):
    item_desc: str
    dept_name: str
    class_name: str
    sub_name: str
    material: str

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.get("/attributes/{style_number}")
async def get_attributes(style_number: str):
    if style_number in MOCK_DB:
        return MOCK_DB[style_number]
    else:
        raise HTTPException(status_code=404, detail="Style number not found")

@app.post("/predict")
async def predict(item: ItemAttributes):
    if not model:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    # Create DataFrame for prediction
    data = pd.DataFrame([item.dict()])
    
    # Predict
    prediction = model.predict(data)[0]
    
    # Get probabilities if available
    top_3 = []
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(data)[0]
        top_3_indices = np.argsort(probs)[-3:][::-1]
        classes = model.classes_
        for idx in top_3_indices:
            top_3.append({
                "code": classes[idx],
                "confidence": float(probs[idx])
            })
    
    return {
        "predicted_code": prediction,
        "top_3": top_3
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
