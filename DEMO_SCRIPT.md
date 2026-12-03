# Video demo script

## Demo #0: the automated pipeline (about 1 min)
1. Show the Prefect dashboard (http://127.0.0.1:4200): the `ai4i-training-pipeline` flow run and its 9 tasks, from `ingest` to `monitor-batch`.
2. Show the `scheduled-retrain` deployment with its weekly cron schedule (`python src/flow.py --cron "0 6 * * 1"`).
3. Show the MLflow experiment: 2 baselines + 3 AutoML runs under one parent run, and the registered `ai4i-failure-classifier` versions with `@champion`.

## Demo #7: clean test (about 2 min)
1. Show `/health` response (model version, semver, run_id, threshold) to prove the registered `@champion` model is deployed.
2. Notebook cell 2 runs the flow; its `monitor-batch (clean)` task POSTs the 2,000 test rows to `/predict`. Cell 4 shows the results table.
3. Show metrics table: AP 0.783, precision 0.884, recall 0.559.
4. Open the Evidently report: note which columns (if any) are flagged in your run; this is the baseline for the comparison.
5. Show the MLflow run with `clean_*` metrics and the monitoring HTML artifact.

## Demo #9: four simulated faults (about 3 min)
The flow runs one `monitor-batch-<scenario>` task per fault. Show the console or Prefect logs, then `demo_metrics.csv`.
1. **`celsius_units`**: air and process temperature minus 273.15 (means 300.0 -> 26.85, 310.0 -> 36.85).
   `ALERT [celsius_units]: drift detected in 2 column(s)` plus a performance alert: AP 0.783 -> 0.527, recall 0.559 -> 0.324.
   Open `celsius_units_monitoring.html`: only `air_temp_k` and `process_temp_k` are flagged. Notebook cell 5 shows one machine flipping from failure (Kelvin) to no failure (Celsius).
2. **`swapped_columns`**: speed and torque swapped. 4 columns drift, and the model flags 100% of machines as failing (AP 0.118).
3. **`high_tool_wear`**: worn tools dominate. Drift alert on `tool_wear_min`, but AP stays 0.802, so no performance alert. Takeaway: drift is a signal to investigate, not proof the model is broken.
4. **`concept_drift`**: same inputs, but overstrain now fails at 90% of the old limits. No drift at all, yet the performance alert fires (recall 0.559 -> 0.396). Takeaway: data-drift monitoring alone misses concept drift; you need labels.
5. Fixes to mention: validate units and ranges at the API, and add a temperature-gap feature that is immune to the Kelvin/Celsius offset.

## Optional: the same model in Docker (about 1 min)
1. `docker run --rm -d -p 8000:8000 --name ai4i-api ai4i-api`, then show Docker Desktop: the container is **healthy**.
2. Open http://localhost:8000/docs and try `/predict` on one row, or show `curl http://localhost:8000/health` (same version, semver and threshold as the registry's `@champion`).
3. `python src/check_api.py --url http://localhost:8000`: clean AP 0.783, Celsius 0.527, the same numbers as the pipeline, because the image packs the exact registry version.
4. `docker stop ai4i-api`.
