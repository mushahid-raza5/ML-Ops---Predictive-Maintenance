"""Send the locked test set (clean + the 4 simulated faults) to a running API and print the metrics.

Use it to check a deployment, e.g. the Docker container:
    docker run --rm -d -p 8000:8000 --name ai4i-api ai4i-api
    python src/check_api.py --url http://localhost:8000

The results should match the pipeline's own production validation (reports/demo_metrics.csv),
because the container serves the same registry version on the same test rows.
For the drift reports and alerts, use the full pipeline (src/flow.py).
"""
import argparse

import pandas as pd
import requests
from sklearn.metrics import average_precision_score, precision_score, recall_score

import data
import monitoring


def check(api_url):
    health = requests.get(f"{api_url}/health", timeout=10).json()
    print(f"API at {api_url}: {health['model_name']} v{health['model_version']} (semver {health['semver']}), "
          f"threshold {health['threshold']:.3f}")
    raw, _ = data.download_raw()
    data.validate_raw(raw)
    _, _, test = data.split(data.prepare(raw))
    rows = {}
    for name, make_batch in monitoring.SCENARIOS.items():
        frame, labels = make_batch(test)
        out = monitoring.infer(api_url, frame, health["model_version"])
        rows[name] = {"average_precision": average_precision_score(labels, out["scores"]),
                      "precision": precision_score(labels, out["predictions"], zero_division=0),
                      "recall": recall_score(labels, out["predictions"], zero_division=0),
                      "predicted_failure_rate": sum(out["predictions"]) / len(frame)}
    table = pd.DataFrame(rows).T
    print(table.round(3).to_string())
    return table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://localhost:8000")
    check(parser.parse_args().url.rstrip("/"))
