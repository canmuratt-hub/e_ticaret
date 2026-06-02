import pandas as pd
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import uvicorn
from engine import initialize_system

app = FastAPI(title="TEKNOFEST AI Search Engine")

# Initialize model
print("Sistem başlatılıyor...")
df, pipeline, f1_score = initialize_system()
print("Sistem hazır!")

class PredictRequest(BaseModel):
    arama_terimi: str
    urun_ismi: str
    urun_kategorisi: str
    urun_ozellikleri: str

@app.post("/api/predict")
def predict(req: PredictRequest):
    pred, conf, text, vec = pipeline.predict(
        req.arama_terimi, req.urun_ismi, req.urun_kategorisi, req.urun_ozellikleri
    )
    explanation = pipeline.explain(vec)
    
    return {
        "prediction": int(pred),
        "confidence": float(conf),
        "explanation": explanation
    }

@app.get("/api/status")
def status():
    return {"f1_score": float(f1_score)}

@app.get("/", response_class=HTMLResponse)
def read_index():
    with open("index.html", "r", encoding="utf-8") as f:
        return f.read()

if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
