import json
from pathlib import Path

import pytest
import yaml

from embedding_service.config import load_params
from embedding_service.pipeline import embed_on_databricks, train_on_databricks
from embedding_service.pipeline.pipeline_results import (
    TASKS,
    results,
    results_folder,
    target_schema,
)

ROOT = Path(__file__).parents[1]
PARAMS = load_params(ROOT / "params.yaml")
BUNDLE = yaml.safe_load((ROOT / "databricks.yml").read_text())
JOB = BUNDLE["resources"]["jobs"]["pipeline"]
TASKS_IN_JOB = {task["task_key"]: task for task in JOB["tasks"]}
ENVIRONMENTS = {item["environment_key"]: item["spec"] for item in JOB["environments"]}
TARGETS = BUNDLE["targets"]


def arguments(task: str) -> dict[str, str]:
    """The parameters of a task as the entry point reads them: flag -> value."""
    parameters = TASKS_IN_JOB[task]["spark_python_task"]["parameters"]
    return dict(zip(parameters[::2], parameters[1::2], strict=True))


def resolved(value: str, target: str) -> str:
    """A value of databricks.yml with the variables of one target filled in."""
    for name, variable in BUNDLE["variables"].items():
        chosen = TARGETS[target].get("variables", {}).get(name, variable.get("default", ""))
        value = value.replace(f"${{var.{name}}}", chosen)
    return value


def test_the_environments_add_what_the_single_task_commands_add():
    # The YAML is written by hand; the lock file decides. This keeps them equal.
    assert ENVIRONMENTS["embed"]["dependencies"] == embed_on_databricks.job_dependencies()
    assert ENVIRONMENTS["train"]["dependencies"] == train_on_databricks.job_dependencies()
    for spec in ENVIRONMENTS.values():
        assert spec["environment_version"] == PARAMS.databricks.environment_version


def test_training_waits_for_the_vectors():
    assert "depends_on" not in TASKS_IN_JOB["embed"]
    assert TASKS_IN_JOB["train"]["depends_on"] == [{"task_key": "embed"}]
    assert JOB["max_concurrent_runs"] == 1


def test_the_job_starts_when_the_product_table_changes_and_cannot_start_itself():
    watched = JOB["trigger"]["table_update"]["table_names"]

    assert "schedule" not in JOB
    for target in TARGETS:
        schema = target_schema(target, ROOT / "databricks.yml")
        tables = load_params(ROOT / "params.yaml", schema=schema).databricks
        assert [resolved(name, target) for name in watched] == [
            f"{tables.catalog}.{tables.schema}.{tables.products_table}"
        ]
        # What the tasks write is not watched: a run does not start the next.
        assert tables.embeddings_table not in "".join(watched)
    # A load in several commits is one run.
    assert JOB["trigger"]["table_update"]["wait_after_last_change_seconds"] >= 60
    # Development mode pauses triggers; no target switches this one off or on by hand.
    assert "pause_status" not in JOB["trigger"]


def test_each_task_runs_a_file_of_the_project_in_its_own_environment():
    for key, task in TASKS_IN_JOB.items():
        assert (ROOT / task["spark_python_task"]["python_file"]).is_file()
        assert task["environment_key"] == key
        assert arguments(key)["--root"] == "${workspace.file_path}"


def test_the_entry_points_know_every_flag_the_job_passes():
    for key, task in TASKS_IN_JOB.items():
        source = (ROOT / task["spark_python_task"]["python_file"]).read_text()
        for flag in arguments(key):
            assert f'"{flag}"' in source


def test_the_results_land_where_they_are_read_in_every_target():
    assert set(TASKS_IN_JOB) == set(TASKS)
    for target in TARGETS:
        schema = target_schema(target, ROOT / "databricks.yml")
        params = load_params(ROOT / "params.yaml", schema=schema)
        for key in TASKS_IN_JOB:
            landed = resolved(arguments(key)["--result"], target)
            assert landed == f"{results_folder(params.databricks)}/{key}.json"
            assert resolved(arguments(key)["--schema"], target) == params.databricks.schema


def test_the_training_task_gets_the_commit_and_the_experiment():
    passed = arguments("train")

    assert passed["--git-commit"] == "${bundle.git.commit}"
    assert passed["--git-dirty"] == "${var.git_dirty}"
    for target in TARGETS:
        experiment = resolved(passed["--experiment"], target)
        assert experiment.endswith(f"/{PARAMS.mlflow.experiment_name}")


def test_only_what_the_tasks_run_is_copied():
    paths = BUNDLE["sync"]["paths"]

    assert paths == ["src", "jobs", "params.yaml"]
    assert all((ROOT / path).exists() for path in paths)


def test_the_file_names_no_workspace_and_no_person():
    text = (ROOT / "databricks.yml").read_text()

    assert "host:" not in text and "databricks.com" not in text and "@" not in text


def test_development_is_a_copy_with_data_of_its_own():
    dev, prod = TARGETS["dev"], TARGETS["prod"]

    assert (dev["mode"], dev["default"]) == ("development", True)
    assert dev["variables"]["schema"] != prod["variables"]["schema"]
    # A sample in development: a change is tried without embedding everything.
    assert int(dev["variables"]["max_products"]) > 0
    # Each copy has an experiment in its own folder, which goes with the copy.
    assert dev["variables"]["experiment"].startswith("${workspace.root_path}/")


def test_production_is_one_copy_of_everything_in_the_schema_of_the_parameters():
    prod = TARGETS["prod"]

    assert prod["mode"] == "production" and "default" not in prod
    assert prod["variables"]["schema"] == PARAMS.databricks.schema
    assert "max_products" not in prod["variables"]
    assert BUNDLE["variables"]["max_products"]["default"] == "0"
    # One place, named in the file, and not the folder every user can write to.
    root = prod["workspace"]["root_path"]
    assert root.endswith("/.bundle/${bundle.name}/${bundle.target}")
    assert not root.startswith("/Workspace/Shared")
    # The single-task commands and the production job share one experiment.
    assert resolved(arguments("train")["--experiment"], "prod").startswith(
        "/Users/${workspace.current_user.userName}/"
    )


def test_an_unknown_target_is_refused():
    with pytest.raises(SystemExit, match="no target 'staging'"):
        target_schema("staging", ROOT / "databricks.yml")


class FakeLake:
    def __init__(self, files: dict[str, bytes]) -> None:
        self.files = files

    def read_file(self, volume_path: str) -> bytes | None:
        return self.files.get(volume_path)


def test_the_results_of_both_tasks_are_shown_with_their_time():
    folder = results_folder(PARAMS.databricks)
    embed = {
        "skipped": True,
        "table": "workspace.embedding_service.product_embeddings",
        "version": 0,
        "input_key": "f" * 64,
        "finished_at": "2026-12-10T14:00:00+00:00",
    }
    lake = FakeLake({f"{folder}/embed.json": json.dumps(embed).encode()})

    text = results(lake, PARAMS.databricks)

    assert "Task embed (finished 2026-12-10T14:00:00+00:00):" in text
    assert "  workspace.embedding_service.product_embeddings already holds the vectors" in text
    assert "Task train:\n  no result in the volume" in text
