"""Ingestion, schema validation and the locked split (src/data.py)."""
import hashlib
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pytest

import data
from config import FEATURES, RAW_FILE, TARGET
from synthetic import FAILURE_FLAGS


def test_download_raw_reads_zip_and_fingerprints_csv(monkeypatch, raw):
    csv = raw.to_csv(index=False).encode()
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        archive.writestr(RAW_FILE, csv)

    class FakeResponse:
        content = buffer.getvalue()

        def raise_for_status(self):
            pass

    monkeypatch.setattr(data.requests, "get", lambda url, timeout: FakeResponse())
    frame, sha256 = data.download_raw()
    assert frame.shape == raw.shape
    assert sha256 == hashlib.sha256(csv).hexdigest()


def test_validate_raw_accepts_clean_data(raw):
    summary = data.validate_raw(raw)
    assert summary["rows"] == len(raw)
    assert summary["failure_rate"] == pytest.approx(raw["Machine failure"].mean())


def _drop_column(raw):
    return raw.drop(columns="Torque [Nm]")


def _add_nan(raw):
    raw.loc[5, "Tool wear [min]"] = np.nan
    return raw


def _unknown_type(raw):
    raw.loc[0, "Type"] = "X"
    return raw


def _non_binary_target(raw):
    raw.loc[0, "Machine failure"] = 2
    return raw


def _celsius(raw):
    raw["Air temperature [K]"] -= 273.15
    return raw


@pytest.mark.parametrize("corrupt, message", [
    (_drop_column, "missing column 'Torque [Nm]'"),
    (_add_nan, "missing values"),
    (_unknown_type, "unknown product types ['X']"),
    (_non_binary_target, "not binary"),
    (_celsius, "outside [250, 350]"),
])
def test_validate_raw_rejects_bad_data(raw, corrupt, message):
    with pytest.raises(ValueError, match="failed validation") as error:
        data.validate_raw(corrupt(raw))
    assert message in str(error.value)


def test_prepare_keeps_only_features_and_target(raw):
    prepared = data.prepare(raw)
    assert list(prepared.columns) == FEATURES + [TARGET]
    assert not set(FAILURE_FLAGS) & set(prepared.columns), "failure-mode flags would leak the label"


def test_split_is_60_20_20_disjoint_and_stratified(splits):
    train, validation, test = splits
    total = len(train) + len(validation) + len(test)
    assert (len(train), len(validation), len(test)) == (0.6 * total, 0.2 * total, 0.2 * total)
    indexes = [set(part.index) for part in splits]
    assert not (indexes[0] & indexes[1] or indexes[0] & indexes[2] or indexes[1] & indexes[2])
    rates = [part[TARGET].mean() for part in splits]
    assert max(rates) - min(rates) < 0.005


def test_split_is_reproducible(raw, splits):
    again = data.split(data.prepare(raw))
    for first, second in zip(splits, again):
        assert first.index.equals(second.index)


def test_encode_features_maps_product_type(raw):
    encoded = data.encode_features(data.prepare(raw))
    assert list(encoded.columns) == FEATURES
    assert set(encoded["product_type"]) == {0, 1, 2}


def test_encode_features_rejects_unknown_product_type(raw):
    prepared = data.prepare(raw)
    prepared.loc[prepared.index[0], "product_type"] = "X"
    with pytest.raises(ValueError, match="unknown product type"):
        data.encode_features(prepared)
