import os
import re
import json
import subprocess
import webbrowser
import joblib
import pandas as pd
import numpy as np
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel

app = FastAPI(title="Twitter Sentiment Analysis API", version="1.0.0")

# Mount static folder
os.makedirs("static", exist_ok=True)
os.makedirs("static/css", exist_ok=True)
os.makedirs("static/js", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load trained model and vectorizer
MODEL_PATH = "sentiment_model.joblib"
STATS_PATH = "dataset_stats.json"

if os.path.exists(MODEL_PATH):
    saved_artifacts = joblib.load(MODEL_PATH)
    vectorizer = saved_artifacts['vectorizer']
    model = saved_artifacts['model']
else:
    vectorizer, model = None, None

if os.path.exists(STATS_PATH):
    with open(STATS_PATH, "r") as f:
        dataset_stats = json.load(f)
else:
    dataset_stats = {}

# Lazy cache of tweets
_tweets_cache = None

def get_tweets_df():
    global _tweets_cache
    if _tweets_cache is None:
        try:
            df = pd.read_csv("train_tweet.csv")
            # keep needed columns
            _tweets_cache = df[["id", "label", "tweet"]].dropna()
        except Exception:
            _tweets_cache = pd.DataFrame(columns=["id", "label", "tweet"])
    return _tweets_cache

def clean_tweet_text(text: str) -> str:
    text = str(text)
    # Remove user handles
    text = re.sub(r'@[A-Za-z0-9_]+', '', text)
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove special characters except alphanumeric, hashtags and spaces
    text = re.sub(r'[^a-zA-Z0-9\s#]', '', text)
    return text.strip()

class PredictRequest(BaseModel):
    text: str

class BatchPredictRequest(BaseModel):
    texts: List[str]

@app.get("/", response_class=HTMLResponse)
async def serve_index():
    return FileResponse("static/index.html")

@app.get("/api/stats")
async def get_stats():
    return dataset_stats

@app.post("/api/predict")
async def predict_sentiment(req: PredictRequest):
    if not model or not vectorizer:
        raise HTTPException(status_code=500, detail="Model is not loaded")
    
    raw_text = req.text.strip()
    if not raw_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    cleaned = clean_tweet_text(raw_text)
    vec = vectorizer.transform([cleaned])
    
    # Decision function and probabilities
    decision = model.decision_function(vec)[0]
    # Logistic sigmoid probability
    prob_neg = 1.0 / (1.0 + np.exp(-decision))
    prob_pos = 1.0 - prob_neg
    
    prediction = int(model.predict(vec)[0])
    
    # Highlight tokens and their weights
    feature_names = vectorizer.get_feature_names_out()
    feature_indices = vec.indices
    coefs = model.coef_[0]
    
    token_impacts = []
    for idx in feature_indices:
        token = feature_names[idx]
        val = vec[0, idx]
        weight = coefs[idx] * val
        token_impacts.append({
            "token": token,
            "weight": round(float(weight), 4),
            "sentiment_bias": "hate/racist" if weight > 0 else "positive/neutral"
        })
    
    token_impacts.sort(key=lambda x: abs(x["weight"]), reverse=True)
    
    label_name = "Negative / Hate Speech" if prediction == 1 else "Positive / Neutral"
    confidence = prob_neg if prediction == 1 else prob_pos
    
    return {
        "text": raw_text,
        "cleaned_text": cleaned,
        "prediction": prediction,
        "sentiment": label_name,
        "confidence": round(float(confidence) * 100, 2),
        "probabilities": {
            "positive_neutral": round(float(prob_pos) * 100, 2),
            "negative_hate": round(float(prob_neg) * 100, 2)
        },
        "score": round(float(decision), 4),
        "token_impacts": token_impacts[:10]
    }

@app.post("/api/batch-predict")
async def batch_predict(req: BatchPredictRequest):
    if not model or not vectorizer:
        raise HTTPException(status_code=500, detail="Model is not loaded")
    
    if not req.texts:
        return {"results": [], "summary": {"total": 0, "positive": 0, "negative": 0}}
    
    cleaned_list = [clean_tweet_text(t) for t in req.texts]
    vecs = vectorizer.transform(cleaned_list)
    decisions = model.decision_function(vecs)
    probs_neg = 1.0 / (1.0 + np.exp(-decisions))
    preds = model.predict(vecs)
    
    results = []
    pos_count = 0
    neg_count = 0
    
    for i, t in enumerate(req.texts):
        pred = int(preds[i])
        prob_neg = float(probs_neg[i])
        prob_pos = 1.0 - prob_neg
        conf = prob_neg if pred == 1 else prob_pos
        if pred == 1:
            neg_count += 1
        else:
            pos_count += 1
            
        results.append({
            "original": t,
            "prediction": pred,
            "sentiment": "Negative / Hate Speech" if pred == 1 else "Positive / Neutral",
            "confidence": round(conf * 100, 1),
            "pos_prob": round(prob_pos * 100, 1),
            "neg_prob": round(prob_neg * 100, 1)
        })
        
    return {
        "results": results,
        "summary": {
            "total": len(req.texts),
            "positive": pos_count,
            "negative": neg_count,
            "pos_percentage": round((pos_count / len(req.texts)) * 100, 1),
            "neg_percentage": round((neg_count / len(req.texts)) * 100, 1)
        }
    }

@app.get("/api/sample-tweets")
async def sample_tweets():
    return [
        {
            "category": "Joyful / Celebration",
            "text": "Happy birthday to my best friend! Wishing you endless love, laughter and unforgettable moments today! #happy #friendship #celebrate",
            "expected": "Positive / Neutral"
        },
        {
            "category": "Fitness & Lifestyle",
            "text": "Starting the week with morning yoga and fresh green smoothie! Staying healthy and positive every single day #healthy #motivation #smile",
            "expected": "Positive / Neutral"
        },
        {
            "category": "Community Support",
            "text": "Thank you so much to all the volunteers who showed up to support our local animal shelter this weekend! #gratitude #love #community",
            "expected": "Positive / Neutral"
        },
        {
            "category": "Discriminatory / Xenophobic",
            "text": "These immigrants are ruining our nation and culture, go back to where you came from! #hate #altright",
            "expected": "Negative / Hate Speech"
        },
        {
            "category": "Racist Speech",
            "text": "These people are biologically inferior and should not be allowed in our neighborhoods #racism #whitepower",
            "expected": "Negative / Hate Speech"
        },
        {
            "category": "Misogynistic / Sexist",
            "text": "Women belong in the kitchen and have no place in leadership or science #sexist",
            "expected": "Negative / Hate Speech"
        }
    ]

@app.get("/api/tweets")
async def get_dataset_tweets(page: int = 1, page_size: int = 15, label: Optional[int] = None, search: Optional[str] = None):
    df = get_tweets_df()
    filtered = df
    if label is not None:
        filtered = filtered[filtered["label"] == label]
    if search:
        filtered = filtered[filtered["tweet"].str.contains(search, case=False, na=False)]
    
    total = len(filtered)
    start = (page - 1) * page_size
    end = start + page_size
    sliced = filtered.iloc[start:end]
    
    items = []
    for _, row in sliced.iterrows():
        items.append({
            "id": int(row["id"]),
            "label": int(row["label"]),
            "sentiment": "Negative / Hate Speech" if row["label"] == 1 else "Positive / Neutral",
            "tweet": row["tweet"]
        })
        
    return {
        "page": page,
        "page_size": page_size,
        "total": total,
        "total_pages": max(1, (total + page_size - 1) // page_size),
        "items": items
    }

@app.post("/api/launch-jupyter")
async def launch_jupyter():
    try:
        # Launch jupyter notebook pointing to Twitter_Sentiment.ipynb in Chrome
        cmd = 'powershell -Command "Start-Process jupyter -ArgumentList \\"notebook Twitter_Sentiment.ipynb --browser=chrome\\""'
        subprocess.Popen(cmd, shell=True)
        return {"status": "success", "message": "Jupyter Notebook launched in Chrome"}
    except Exception as e:
        return {"status": "error", "message": str(e)}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=True)
