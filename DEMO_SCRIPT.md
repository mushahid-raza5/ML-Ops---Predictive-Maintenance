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

## Demo #9: changed test (about 2 min)
1. Show the change: air and process temperature minus 273.15 (means 300.0 -> 26.85, 310.0 -> 36.85).
2. The flow's `monitor-batch (changed)` task sends the changed rows to the same endpoint and prints `ALERT [changed]: drift detected in 2 column(s)`. Cell 5 shows one machine flipping from failure (Kelvin) to no failure (Celsius).
3. Show metrics: AP 0.783 -> 0.527, recall 0.559 -> 0.324, predicted failure rate 2.15% -> 1.20%.
4. Open the Evidently report: `air_temp_k` and `process_temp_k` flagged as drifted (25% of columns); other columns not.
5. Takeaway: the monitor catches the fault before labels arrive; the model silently misses failures.
6. Mention the fix: temperature-gap feature makes the model invariant to the offset.
