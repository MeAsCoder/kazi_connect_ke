"""Kazi Connect — model service (trade classification + urgency + worker ranking).

Serves the three trained artifacts from the notebook over HTTP so the Next.js app can
get a complete matching decision from one call.

Endpoints:
  GET  /health           -> liveness + which artifacts are loaded
  POST /predict-trade    -> {text} -> {trades, confidence}
  POST /predict-urgency  -> {text} -> {urgency, confidence}
  POST /match            -> {text, area?} -> {trades, urgency, workers:[ranked]}
"""
import os
import re

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

HERE = os.path.dirname(os.path.abspath(__file__))
_p = lambda n: os.path.join(HERE, n)
_S = {}


def _clean(t: str) -> str:
    t = str(t).lower()
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"<.*?>", " ", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load():
    if _S:
        return _S
    trade = joblib.load(os.environ.get("TRADE_MODEL_PATH", _p("trade_classifier.joblib")))
    _S["trade"] = trade["pipeline"]; _S["labels"] = trade["labels"]
    _S["urg"] = joblib.load(_p("urgency_classifier.joblib"))["pipeline"]
    rk = joblib.load(_p("ranking_model.joblib"))
    _S["ranker"] = rk["model"]; _S["area_xy"] = rk["area_xy"]
    _S["workers"] = pd.read_csv(_p("workers.csv"))
    return _S


def _dist(a, b, axy):
    if a not in axy or b not in axy:
        return 5.0
    (x1, y1), (x2, y2) = axy[a], axy[b]
    return ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5


def _feats(job_area, urgent, tc, w, axy):
    prox = 1 / (1 + _dist(job_area, w["area"], axy))
    return [tc, prox, (w["rating"] - 3) / 2, min(w["jobs_done"] / 300, 1.0),
            w["reliability"], (w["price_level"] - 1) / 2, float(urgent), float(urgent) * prox]


def _trades(text, thr=0.45):
    s = load(); p = s["trade"].predict_proba([_clean(text)])[0]; lab = s["labels"]
    order = np.argsort(p)[::-1]
    chosen = [lab[i] for i in order if p[i] >= thr] or [lab[int(order[0])]]
    return chosen, {lab[i]: float(p[i]) for i in range(len(lab))}


def _urgency(text):
    pr = float(load()["urg"].predict_proba([_clean(text)])[0, 1])
    return ("urgent" if pr >= 0.5 else "routine"), round(pr, 3)


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class MatchIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)
    area: str | None = None
    top_n: int = 3


app = FastAPI(title="Kazi Connect Model Service", version="2.0.0")
app.add_middleware(CORSMiddleware,
    allow_origins=[o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "http://localhost:3000").split(",")],
    allow_methods=["*"], allow_headers=["*"])


@app.on_event("startup")
def _warm():
    load()


@app.get("/health")
def health():
    s = load()
    return {"status": "ok", "trades": len(s["labels"]), "workers": int(len(s["workers"])),
            "capabilities": ["trade", "urgency", "ranking"]}


@app.post("/predict-trade")
def predict_trade(p: TextIn):
    trades, conf = _trades(p.text)
    return {"trades": trades, "confidence": {t: round(conf[t], 3) for t in trades}}


@app.post("/predict-urgency")
def predict_urgency(p: TextIn):
    label, pr = _urgency(p.text)
    return {"urgency": label, "confidence": pr}


@app.post("/match")
def match(p: MatchIn):
    s = load()
    trades, conf = _trades(p.text)
    label, pr = _urgency(p.text)
    urgent = 1 if label == "urgent" else 0
    areas = list(s["area_xy"])
    job_area = p.area or next((a for a in areas if a.lower() in p.text.lower()), "Westlands")
    pool = s["workers"][(s["workers"]["trade"].isin(trades)) & (s["workers"]["available"])]
    ranked = []
    for _, w in pool.iterrows():
        score = float(s["ranker"].predict_proba([_feats(job_area, urgent, conf.get(w["trade"], 0.5), w, s["area_xy"])])[0, 1])
        ranked.append((score, w))
    ranked.sort(key=lambda z: -z[0])
    workers = [{"name": w["name"], "trade": w["trade"], "area": w["area"], "rating": float(w["rating"]),
                "jobs_done": int(w["jobs_done"]), "match_score": round(s_, 3)} for s_, w in ranked[:p.top_n]]
    return {"trades": trades, "urgency": label, "urgency_confidence": pr, "job_area": job_area, "workers": workers}
