"""Synthetic AI4I-shaped data for the tests and the CI Docker job (no pytest needed to import it).

It follows two of the real AI4I failure rules (overstrain and heat dissipation), so models have a
real signal to learn and the drift scenarios behave like they do on the real data.
"""
import numpy as np
import pandas as pd

FAILURE_FLAGS = ["TWF", "HDF", "PWF", "OSF", "RNF"]


def make_raw(n=3000, seed=0):
    """A raw frame with the UCI column names, ~3-5% failures, all values inside data.VALID_RANGES."""
    rng = np.random.default_rng(seed)
    product = rng.choice(["L", "M", "H"], size=n, p=[0.6, 0.3, 0.1])
    air = rng.normal(300, 2, n)
    process = air + 10 + rng.normal(0, 1, n)
    speed = rng.normal(1540, 180, n).clip(1170, 2890)
    torque = rng.normal(40, 10, n).clip(3, 77)
    wear = rng.integers(0, 254, n).astype(float)
    overstrain = wear * torque > pd.Series(product).map({"L": 11_000, "M": 12_000, "H": 13_000}).to_numpy()
    heat = (process - air < 8.6) & (speed < 1380)
    raw = pd.DataFrame({
        "UDI": np.arange(1, n + 1), "Product ID": [f"{p}{i:05d}" for i, p in enumerate(product)],
        "Type": product, "Air temperature [K]": air, "Process temperature [K]": process,
        "Rotational speed [rpm]": speed, "Torque [Nm]": torque, "Tool wear [min]": wear,
        "Machine failure": (overstrain | heat).astype(int)})
    for flag in FAILURE_FLAGS:
        raw[flag] = 0
    raw["OSF"], raw["HDF"] = overstrain.astype(int), heat.astype(int)
    return raw
