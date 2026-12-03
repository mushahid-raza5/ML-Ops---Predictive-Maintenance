"""The Prefect flow wiring (src/flow.py). The full run needs the internet and ~2 minutes, so it is
not part of the test suite; this checks that the flow and every stage import and are named as expected."""
import flow


def test_flow_and_tasks_are_defined():
    assert flow.training_pipeline.name == "ai4i-training-pipeline"
    tasks = [flow.ingest, flow.validate_schema, flow.split, flow.train_and_select, flow.register_model,
             flow.deploy_api, flow.build_reference, flow.monitor_batch]
    assert [t.name for t in tasks] == ["ingest", "validate-schema", "split", "train-and-select",
                                       "register-model", "deploy-api", "build-reference", "monitor-batch"]
    assert flow.ingest.retries == 2
