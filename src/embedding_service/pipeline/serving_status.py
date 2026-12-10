"""Which version of the model does the serving endpoint serve, and is it up?

Three places name a version of the classifier: databricks.yml (what a deploy
asks the endpoint to serve), the endpoint (what it serves now, and what it is
still switching to) and the alias "champion" in Unity Catalog (what the
project calls released). This reads all three and says where they disagree.
It changes nothing.

Run with: uv run python -m embedding_service.pipeline.serving_status
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound

from embedding_service.pipeline.pipeline_results import BUNDLE_FILE, target_schema
from embedding_service.pipeline.promote_on_databricks import workspace_client

TARGET = "prod"
ALIAS = "champion"


def declared(bundle_file: Path = BUNDLE_FILE, target: str = TARGET) -> dict[str, str]:
    """The endpoint as databricks.yml asks for it: its name, the model, the version."""
    resources = yaml.safe_load(bundle_file.read_text())["targets"][target].get("resources", {})
    endpoints = resources.get("model_serving_endpoints", {})
    if len(endpoints) != 1:
        raise SystemExit(f"{bundle_file} declares {len(endpoints)} endpoints in {target!r}.")
    (endpoint,) = endpoints.values()
    (entity,) = endpoint["config"]["served_entities"]
    schema = target_schema(target, bundle_file)
    return {
        "name": endpoint["name"],
        "model": entity["entity_name"].replace("${var.schema}", schema),
        "version": str(entity["entity_version"]),
    }


def versions(config: dict[str, Any] | None) -> list[str]:
    return [str(entity["entity_version"]) for entity in (config or {}).get("served_entities", [])]


def deployments(config: dict[str, Any] | None) -> list[str]:
    """What each served version says about its own container."""
    entities = (config or {}).get("served_entities", [])
    return [entity.get("state", {}).get("deployment", "unknown") for entity in entities]


def status(serving: Any, registry: Any, asked: dict[str, str]) -> dict[str, Any]:
    """What is asked for, what is served, what is released."""
    found: dict[str, Any] = {"asked": asked, "exists": False}
    found["champion"] = str(registry.get_model_version_by_alias(asked["model"], ALIAS).version)
    try:
        endpoint = serving.get(asked["name"]).as_dict()
    except NotFound:
        return found
    state = endpoint.get("state", {})
    return found | {
        "exists": True,
        "ready": state.get("ready"),
        "config_update": state.get("config_update"),
        "served": versions(endpoint.get("config")),
        "deployment": deployments(endpoint.get("config")),
        "pending": versions(endpoint.get("pending_config")),
    }


def describe(found: dict[str, Any]) -> str:
    asked = found["asked"]
    lines = [
        f"Endpoint {asked['name']} for {asked['model']}",
        f"  databricks.yml asks for version {asked['version']}",
        f'  "{ALIAS}" in Unity Catalog is version {found["champion"]}',
    ]
    if not found["exists"]:
        lines.append(
            '  The endpoint does not exist: "make dbx-deploy BUNDLE_TARGET=prod" creates it.'
        )
    else:
        served = ", ".join(found["served"]) or "nothing yet"
        containers = ", ".join(found["deployment"]) or "none"
        lines.append(f"  The endpoint serves version {served}: {found['ready']}")
        lines.append(f"  Its container: {containers}")
        if found["pending"]:
            pending = ", ".join(found["pending"])
            lines.append(f"  It is switching to version {pending}: {found['config_update']}")
        elif found["config_update"] != "NOT_UPDATING":
            lines.append(f"  Its last change: {found['config_update']}")
    if asked["version"] != found["champion"]:
        lines.append(
            f"Not in step: the file asks for version {asked['version']}, "
            f'"{ALIAS}" is version {found["champion"]}.'
        )
    elif found["exists"] and found["served"] != [asked["version"]]:
        lines.append("Not in step yet: the endpoint does not serve what the file asks for.")
    elif found["exists"] and found["ready"] == "READY":
        lines.append("In step: the file, the endpoint and the alias name the same version.")
    return "\n".join(lines)


def main() -> None:
    print(describe(status(WorkspaceClient().serving_endpoints, workspace_client(), declared())))


if __name__ == "__main__":
    main()
