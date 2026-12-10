from pathlib import Path

import pytest
import yaml
from databricks.sdk.errors import NotFound

from embedding_service.config import load_params
from embedding_service.pipeline.serving_status import declared, describe, status
from embedding_service.tables import full_name

ROOT = Path(__file__).parents[1]
BUNDLE_FILE = ROOT / "databricks.yml"
BUNDLE = yaml.safe_load(BUNDLE_FILE.read_text())
NAMES = load_params(ROOT / "params.yaml").databricks
ASKED = {"name": "endpoint", "model": "workspace.schema.model", "version": "1"}


class Version:
    def __init__(self, version: int) -> None:
        self.version = version


class Registry:
    def __init__(self, champion: int = 1) -> None:
        self.champion = champion

    def get_model_version_by_alias(self, model: str, alias: str) -> Version:
        assert (model, alias) == (ASKED["model"], "champion")
        return Version(self.champion)


class Endpoint:
    def __init__(self, content: dict) -> None:
        self.content = content

    def as_dict(self) -> dict:
        return self.content


class Serving:
    def __init__(self, content: dict | None) -> None:
        self.content = content

    def get(self, name: str) -> Endpoint:
        if self.content is None:
            raise NotFound(f"Endpoint with name '{name}' does not exist.")
        return Endpoint(self.content)


def serving(
    version: str,
    ready: str = "READY",
    update: str = "NOT_UPDATING",
    pending=None,
    up: str = "DEPLOYMENT_READY",
):
    content = {
        "state": {"ready": ready, "config_update": update},
        "config": {"served_entities": [{"entity_version": version, "state": {"deployment": up}}]}
        if version
        else None,
    }
    if pending:
        content["pending_config"] = {"served_entities": [{"entity_version": pending}]}
    return Serving(content)


def test_the_endpoint_serves_the_registered_model_of_the_production_schema():
    asked = declared(BUNDLE_FILE)

    assert asked["model"] == full_name(NAMES.catalog, NAMES.schema, NAMES.model_name)
    assert asked["version"].isdigit()
    assert asked["name"] == "embedding-service-classifier"


def test_only_production_serves_and_the_endpoint_stops_when_nobody_asks():
    assert "resources" not in BUNDLE["targets"]["dev"]
    assert "model_serving_endpoints" not in BUNDLE["resources"]
    endpoints = BUNDLE["targets"]["prod"]["resources"]["model_serving_endpoints"]
    (entity,) = endpoints["classifier"]["config"]["served_entities"]
    assert entity["scale_to_zero_enabled"] is True
    assert entity["workload_size"] == "Small"
    # A string in the file: YAML would read a bare 1 as a number.
    assert entity["entity_version"] == "1"


def test_before_the_first_deploy_there_is_no_endpoint():
    found = status(Serving(None), Registry(), ASKED)

    assert found == {"asked": ASKED, "exists": False, "champion": "1"}
    assert "does not exist" in describe(found)
    assert "In step" not in describe(found)


def test_a_ready_endpoint_with_the_released_version_is_in_step():
    text = describe(status(serving("1"), Registry(), ASKED))

    assert "The endpoint serves version 1: READY\n  Its container: DEPLOYMENT_READY" in text
    assert "In step: the file, the endpoint and the alias name the same version." in text


def test_an_endpoint_that_is_still_starting_is_not_called_in_step():
    starting = serving("", ready="NOT_READY", update="IN_PROGRESS", pending="1")

    text = describe(status(starting, Registry(), ASKED))

    assert "serves version nothing yet: NOT_READY\n  Its container: none" in text
    assert "It is switching to version 1: IN_PROGRESS" in text
    assert "Not in step yet" in text


def test_a_promotion_the_file_does_not_know_is_reported():
    text = describe(status(serving("1"), Registry(champion=2), ASKED))

    assert 'Not in step: the file asks for version 1, "champion" is version 2.' in text


def test_a_failed_change_is_shown():
    text = describe(status(serving("1", update="UPDATE_FAILED"), Registry(), ASKED))

    assert "Its last change: UPDATE_FAILED" in text


def test_a_target_without_an_endpoint_is_refused():
    with pytest.raises(SystemExit, match="declares 0 endpoints"):
        declared(BUNDLE_FILE, target="dev")
