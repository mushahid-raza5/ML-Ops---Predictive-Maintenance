"""Data ingestion, schema validation and the locked train/validation/test split."""
import hashlib
from io import BytesIO
from zipfile import ZipFile

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

from config import DATA_URL, FEATURES, PRODUCT_CODES, RAW_FILE, SEED, SENSOR_COLUMNS, TARGET

# Physically plausible ranges for each sensor. Values outside them mean a broken feed or wrong units.
VALID_RANGES = {"Air temperature [K]": (250, 350), "Process temperature [K]": (250, 350),
                "Rotational speed [rpm]": (0, 5000), "Torque [Nm]": (0, 200), "Tool wear [min]": (0, 400)}
RAW_COLUMNS = ["Type", "Machine failure", *SENSOR_COLUMNS]


def download_raw():
    """Download the UCI zip and return (raw DataFrame, sha256 of the CSV) so each run records its exact data."""
    response = requests.get(DATA_URL, timeout=60)
    response.raise_for_status()
    with ZipFile(BytesIO(response.content)) as archive:
        content = archive.read(RAW_FILE)
    return pd.read_csv(BytesIO(content)), hashlib.sha256(content).hexdigest()


def validate_raw(raw):
    """Check the raw schema before anything is trained on it. Raises ValueError listing every problem."""
    problems = [f"missing column {c!r}" for c in RAW_COLUMNS if c not in raw.columns]
    if not problems:
        if raw[RAW_COLUMNS].isna().any().any():
            problems.append("missing values in model columns")
        bad_types = set(raw["Type"]) - set(PRODUCT_CODES)
        if bad_types:
            problems.append(f"unknown product types {sorted(bad_types)}")
        if not set(raw["Machine failure"]).issubset({0, 1}):
            problems.append("target 'Machine failure' is not binary 0/1")
        for column, (low, high) in VALID_RANGES.items():
            outside = int((~raw[column].between(low, high)).sum())
            if outside:
                problems.append(f"{outside} rows of {column!r} outside [{low}, {high}]")
    if problems:
        raise ValueError("Raw data failed validation: " + "; ".join(problems))
    return {"rows": len(raw), "failure_rate": float(raw["Machine failure"].mean())}


def prepare(raw):
    """Rename to snake_case and keep only the model inputs and the target.

    The five failure-mode flags (TWF, HDF, PWF, OSF, RNF) are dropped: together they define the label.
    """
    renamed = raw.rename(columns={"Machine failure": TARGET, "Type": "product_type", **SENSOR_COLUMNS})
    return renamed[FEATURES + [TARGET]].copy()


def split(data):
    """Stratified 60/20/20 split with a fixed seed. The test set stays untouched until production validation."""
    development, test = train_test_split(data, test_size=0.20, random_state=SEED, stratify=data[TARGET])
    train, validation = train_test_split(development, test_size=0.25, random_state=SEED,
                                         stratify=development[TARGET])
    return train, validation, test


def split_summary(parts):
    """Rows, failures and failure rate per split, e.g. split_summary({"train": train, ...})."""
    return pd.DataFrame({name: {"rows": len(p), "failures": int(p[TARGET].sum()), "rate": p[TARGET].mean()}
                         for name, p in parts.items()}).T


def encode_features(frame):
    """Model input matrix: the six features, with product type mapped L/M/H -> 0/1/2."""
    out = frame[FEATURES].copy()
    out["product_type"] = out["product_type"].map(PRODUCT_CODES)
    if out.isna().any().any():
        raise ValueError("Missing values or unknown product type.")
    return out
