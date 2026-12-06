"""RUL prediction service: Feast online store -> MLflow registry models -> JSON.

Run from the project folder:
    python -m uvicorn serve.app:app --port 8000
"""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from feast import FeatureStore

PROJECT_DIR = Path(__file__).resolve().parent.parent
FEATURE_VIEW = "engine_sensor_features"
REG_MODEL, ALERT_MODEL = "cmapss_rul_regressor", "cmapss_alert_classifier"

state = {}


def _champion(name):
    """Load the 'champion' version of a registered model plus the params of the run that produced it."""
    client = mlflow.MlflowClient()
    version = client.get_model_version_by_alias(name, "champion")
    run = client.get_run(version.run_id)
    features = json.loads(Path(client.download_artifacts(version.run_id, "features.json")).read_text())["features"]
    model = mlflow.pyfunc.load_model(f"models:/{name}@champion")
    return model, version.version, run.data.params, features


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(f"sqlite:///{(PROJECT_DIR / 'mlflow_rul.db').as_posix()}")
    state["store"] = FeatureStore(repo_path=str(PROJECT_DIR / "feature_repo"))
    state["reg"], state["reg_version"], _, state["features"] = _champion(REG_MODEL)
    state["clf"], state["clf_version"], clf_params, _ = _champion(ALERT_MODEL)
    state["alert_threshold"] = float(clf_params["alert_threshold"])
    state["alert_horizon"] = int(clf_params["alert_horizon"])
    yield
    state.clear()


app = FastAPI(title="Turbofan RUL service", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "regressor_version": state.get("reg_version"),
            "alert_model_version": state.get("clf_version")}


@app.get("/rul/{engine_id}")
def predict_rul(engine_id: str):
    refs = [f"{FEATURE_VIEW}:{f}" for f in state["features"]]
    row = state["store"].get_online_features(features=refs, entity_rows=[{"engine_id": engine_id}]).to_df()
    if row[state["features"]].isna().all(axis=1).iloc[0]:
        raise HTTPException(status_code=404, detail=f"No features in online store for engine '{engine_id}'")

    X = row[state["features"]].astype("float32")
    rul = float(np.clip(np.asarray(state["reg"].predict(X)).ravel()[0], 0, None))
    prob = float(np.asarray(state["clf"].predict(X)).ravel()[0])
    return {
        "engine_id": engine_id,
        "last_cycle": int(row["cycle"].iloc[0]),
        "predicted_rul_cycles": round(rul, 1),
        "alert_within_cycles": state["alert_horizon"],
        "alert_probability": round(prob, 3),
        "maintenance_alert": prob >= state["alert_threshold"],
        "model_versions": {"regressor": state["reg_version"], "alert": state["clf_version"]},
    }
