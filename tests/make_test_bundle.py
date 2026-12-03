"""Write a small model bundle to docker/model/ for CI, so the Docker image can be built and
smoke-tested without running the full pipeline. Same format as src/export_model.py produces."""
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlflow.sklearn  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

import data  # noqa: E402
import export_model  # noqa: E402
from config import TARGET  # noqa: E402
from synthetic import make_raw  # noqa: E402

train = data.prepare(make_raw())
X = data.encode_features(train)
model = LogisticRegression(max_iter=1000).fit(X, train[TARGET])
shutil.rmtree(export_model.BUNDLE_DIR, ignore_errors=True)
mlflow.sklearn.save_model(model, export_model.BUNDLE_DIR, input_example=X.head(3))
print(export_model.write_serving_info(export_model.BUNDLE_DIR, 0, "0.0.0-ci", "ci", 0.5))
