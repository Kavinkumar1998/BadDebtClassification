from __future__ import annotations

import hmac
import logging
import os
import tempfile
import threading
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse


LOGGER = logging.getLogger("bad_debt_app")
BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
PRIVATE_DIR = Path(os.environ.get("PRIVATE_DATA_DIR", PROJECT_DIR / "private"))
MODEL_PATH = Path(os.environ.get("MODEL_PATH", PRIVATE_DIR / "model.joblib"))
MAX_UPLOAD_BYTES = 512 * 1024 * 1024
DETAIL_FIELDS = {
    "RISK_SCORE": "Existing risk score",
    "DEFAULT_AMT": "Default amount",
    "ENQUIRIES_6M": "Enquiries (6 months)",
    "ENQUIRIES_12M": "Enquiries (12 months)",
    "DEROGATORIES": "Derogatories",
    "DEFAULTS_12M": "Defaults (12 months)",
    "LICENCE_AVAILABLE": "Licence available",
    "RESIDENTIAL": "Residential status",
    "CD_OCCUPATION": "Occupation",
    "SCORECARD": "Scorecard",
    "DOC_TYPE": "Document type",
    "VISA_TYPE": "Visa type",
    "EMPLOYED_TYPE": "Employment type",
}

app = FastAPI(
    title="Bad Debt Risk Explorer",
    docs_url=None,
    redoc_url=None,
    openapi_url=None,
)
_bundle_cache: tuple[dict[str, Any], pd.DataFrame] | None = None
_bundle_lock = threading.Lock()


def _normalize_customer_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():
        return text[:-2]
    return text


def _private_path(path: Path) -> bool:
    try:
        path.resolve().relative_to(PRIVATE_DIR.resolve())
        return True
    except ValueError:
        return False


def _make_demo_customers(bundle: dict[str, Any]) -> pd.DataFrame:
    profiles = [
        (250, 0, 0, 0, 0, 0),
        (450, 0, 1, 2, 0, 0),
        (550, 250, 2, 4, 0, 0),
        (700, 1500, 3, 7, 1, 0),
        (850, 5000, 5, 12, 2, 1),
        (1000, 0, 0, 0, 0, 0),
    ]
    feature_columns = bundle["feature_columns"]
    categorical_columns = bundle["categorical_columns"]
    rows = []
    for index, values in enumerate(profiles, start=1):
        row = {column: 0.0 for column in feature_columns}
        for column in categorical_columns:
            row[column] = "Synthetic demo"
        for column, value in zip(
            (
                "RISK_SCORE",
                "DEFAULT_AMT",
                "ENQUIRIES_6M",
                "ENQUIRIES_12M",
                "DEROGATORIES",
                "DEFAULTS_12M",
            ),
            values,
        ):
            if column in row:
                row[column] = value
        row["Customer"] = f"DEMO-{index:03d}"
        rows.append(row)
    return pd.DataFrame(rows)


def _get_bundle() -> tuple[dict[str, Any], pd.DataFrame]:
    global _bundle_cache
    if _bundle_cache is not None:
        return _bundle_cache
    with _bundle_lock:
        if _bundle_cache is not None:
            return _bundle_cache
        if not MODEL_PATH.is_file():
            raise HTTPException(
                status_code=503,
                detail="The trained model is not installed yet.",
            )
        try:
            bundle = joblib.load(MODEL_PATH)
            required = {
                "model",
                "preprocessor",
                "selector",
                "feature_columns",
                "categorical_columns",
                "positive_index",
                "bootstrap_models",
            }
            if not isinstance(bundle, dict) or not required.issubset(bundle):
                raise ValueError("Model artifact is missing required fields.")
            customers = _make_demo_customers(bundle)
        except (OSError, EOFError, ValueError, KeyError, ImportError, AttributeError, pd.errors.ParserError):
            LOGGER.exception("Could not load the trained model artifact.")
            raise HTTPException(
                status_code=503,
                detail="The trained model could not be loaded. Check server logs.",
            ) from None
        _bundle_cache = (bundle, customers)
        return _bundle_cache


def _require_bearer(header: str | None, env_name: str) -> None:
    expected = os.environ.get(env_name, "")
    if not expected:
        raise HTTPException(status_code=503, detail=f"{env_name} is not configured.")
    provided = header.removeprefix("Bearer ").strip() if header else ""
    if not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid access key.")


def _json_value(value: Any) -> str | int | float | bool | None:
    if pd.isna(value):
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def _make_prediction(bundle: dict[str, Any], row: pd.Series) -> dict[str, Any]:
    frame = pd.DataFrame(
        [{column: row.get(column, np.nan) for column in bundle["feature_columns"]}]
    )
    placeholder_values = {"", "-", "na", "n/a", "null", "none", "missing"}
    for column in bundle["categorical_columns"]:
        values = frame[column].astype("string").str.strip()
        frame[column] = values.where(
            ~values.str.casefold().isin(placeholder_values), np.nan
        ).astype(object)

    encoded = bundle["preprocessor"].transform(frame)
    selected = bundle["selector"].transform(encoded)
    if hasattr(selected, "toarray"):
        selected = selected.toarray()
    selected = np.asarray(selected, dtype=np.float32)

    model = bundle["model"]
    positive_index = bundle["positive_index"]
    raw_score = float(model.predict_proba(selected)[0, positive_index])
    bootstrap_scores = [
        float(estimator.predict_proba(selected)[0, positive_index])
        for estimator in bundle["bootstrap_models"]
    ]
    if not bootstrap_scores:
        raise HTTPException(status_code=503, detail="Model uncertainty estimates are unavailable.")
    lower, upper = np.quantile(bootstrap_scores, [0.025, 0.975])
    return {
        "raw_risk_score": raw_score,
        "confidence_interval": {
            "lower": float(lower),
            "upper": float(upper),
            "level": 0.95,
            "method": "bootstrap refit percentile interval",
        },
        "verdict": "Bad" if raw_score >= 0.5 else "Good",
    }


async def _save_upload(request: Request, destination: Path) -> int:
    if not _private_path(destination):
        raise HTTPException(status_code=500, detail="Artifact destination is outside private storage.")
    content_length = request.headers.get("content-length")
    if content_length:
        try:
            if int(content_length) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Upload is too large.")
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid Content-Length header.") from None

    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    byte_count = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=PRIVATE_DIR, prefix=".upload-", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            async for chunk in request.stream():
                byte_count += len(chunk)
                if byte_count > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail="Upload is too large.")
                temporary_file.write(chunk)
        if byte_count == 0:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        temporary_path.replace(destination)
    except OSError:
        LOGGER.exception("Could not save an uploaded private artifact.")
        raise HTTPException(status_code=500, detail="Could not save the private artifact.") from None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return byte_count


@app.get("/")
def home() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/admin")
def admin() -> FileResponse:
    return FileResponse(BASE_DIR / "static" / "admin.html")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/status")
def status() -> dict[str, bool]:
    return {"model_installed": MODEL_PATH.is_file()}


@app.get("/api/customer-options")
def customer_options() -> dict[str, list[str]]:
    _, customers = _get_bundle()
    customer_ids = [
        _normalize_customer_id(value)
        for value in customers["Customer"].head(50)
    ]
    return {"customer_ids": customer_ids}


@app.get("/api/customers/{customer_id}")
def customer_prediction(
    customer_id: str,
) -> dict[str, Any]:
    bundle, customers = _get_bundle()
    normalized_id = _normalize_customer_id(customer_id)
    matches = customers.loc[customers["Customer"].map(_normalize_customer_id) == normalized_id]
    if matches.empty:
        raise HTTPException(status_code=404, detail="Customer ID was not found.")

    customer = matches.iloc[0]
    details = [
        {"label": label, "value": _json_value(customer[column])}
        for column, label in DETAIL_FIELDS.items()
        if column in customer.index and _json_value(customer[column]) is not None
    ]
    prediction = _make_prediction(bundle, customer)
    return {
        "customer_id": normalized_id,
        "details": details,
        "model_name": "CatBoost",
        **prediction,
        "disclaimer": (
            "Exploratory, uncalibrated model output only. The interval reflects bootstrap model "
            "variation; it is not a calibrated guarantee or a lending decision."
        ),
    }


@app.put("/api/admin/model", status_code=200)
async def upload_model(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, int | str]:
    _require_bearer(authorization, "ARTIFACT_UPLOAD_TOKEN")
    uploaded_bytes = await _save_upload(request, MODEL_PATH)
    global _bundle_cache
    _bundle_cache = None
    return {"status": "uploaded", "bytes": uploaded_bytes}
