"""EDA figures for the slide deck (training split only, same split as the pipeline)."""
import matplotlib.pyplot as plt

import data
from config import REPO, SENSOR_COLUMNS

OUT = REPO / "assets"
raw, _ = data.download_raw()
data.validate_raw(raw)
train, _, _ = data.split(data.prepare(raw))
cols = {**SENSOR_COLUMNS, "Type": "product_type", "Machine failure": "machine_failure"}
C0, C1 = "#3d7488", "#ce6753"
plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

fig, ax = plt.subplots(figsize=(4.6, 3.6))
counts = train.machine_failure.value_counts().sort_index()
ax.bar(["No failure", "Failure"], counts.values, color=[C0, C1])
for i, v in enumerate(counts.values): ax.text(i, v, f"{v:,}", ha="center", va="bottom")
ax.set_title("Training class balance"); fig.tight_layout(); fig.savefig(OUT / "eda_balance.png", dpi=200)

fig, axes = plt.subplots(1, 5, figsize=(13, 3.2))
for ax, c in zip(axes, list(cols.values())[:5]):
    ax.boxplot([train.loc[train.machine_failure == k, c] for k in (0, 1)], tick_labels=["OK", "Fail"])
    ax.set_title(c)
fig.tight_layout(); fig.savefig(OUT / "eda_boxplots.png", dpi=200)

fig, ax = plt.subplots(figsize=(4.6, 3.6))
rate = train.groupby("product_type").machine_failure.mean().reindex(["L", "M", "H"]) * 100
ax.bar(rate.index, rate.values, color=C0)
for i, v in enumerate(rate.values): ax.text(i, v, f"{v:.1f}%", ha="center", va="bottom")
ax.set_title("Failure rate by product type"); ax.set_ylabel("%")
fig.tight_layout(); fig.savefig(OUT / "eda_type.png", dpi=200)

fig, ax = plt.subplots(figsize=(4.6, 3.6))
for k, c, n in ((0, C0, "No failure"), (1, C1, "Failure")):
    s = train[train.machine_failure == k]
    ax.scatter(s.speed_rpm, s.torque_nm, s=6 if k == 0 else 14, alpha=.4 if k == 0 else .9, color=c, label=n)
ax.set_xlabel("Speed (rpm)"); ax.set_ylabel("Torque (Nm)"); ax.legend(frameon=False)
ax.set_title("Torque vs speed"); fig.tight_layout(); fig.savefig(OUT / "eda_scatter.png", dpi=200)
print(train.groupby("machine_failure")[list(cols.values())[:5]].mean().round(2).to_string())
print(rate.round(2).to_string())
