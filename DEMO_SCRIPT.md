# Video demo script

## Demo #7: clean test (about 2 min)
1. Show `/health` response (model version, semver, run_id, threshold) to prove the registered `@champion` model is deployed.
2. Run the "Clean held-out test" cell: POST 2,000 rows to `/predict`.
3. Show metrics table: AP 0.783, precision 0.884, recall 0.559.
4. Open the Evidently report: note which columns (if any) are flagged in your run; this is the baseline for the comparison.
5. Show the MLflow run with `clean_*` metrics and the monitoring HTML artifact.

## Demo #9: changed test (about 2 min)
1. Show the change: air and process temperature minus 273.15 (means 300.0 -> 26.85, 310.0 -> 36.85).
2. Run the changed-test cell against the same endpoint.
3. Show metrics: AP 0.783 -> 0.527, recall 0.559 -> 0.324, predicted failure rate 2.15% -> 1.20%.
4. Open the Evidently report: `air_temp_k` and `process_temp_k` flagged as drifted (25% of columns); other columns not.
5. Takeaway: the monitor catches the fault before labels arrive; the model silently misses failures.
6. Mention the fix: temperature-gap feature makes the model invariant to the offset.
