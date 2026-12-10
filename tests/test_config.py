from pathlib import Path

import pytest

from embedding_service.config import flatten, load_params

PARAMS_FILE = Path(__file__).parents[1] / "params.yaml"


def test_params_file_loads():
    params = load_params(PARAMS_FILE)
    assert params.data.max_products > 0
    assert 0 < params.classifier.test_size < 1
    assert params.mlflow.registered_model_name


def test_dataset_and_model_are_pinned_to_a_commit():
    params = load_params(PARAMS_FILE)
    for revision in (params.data.source_revision, params.embedding.model_revision):
        assert len(revision) == 40, "pin a full commit hash, not a branch name"


def test_flatten_prefixes_keys():
    params = load_params(PARAMS_FILE)
    flat = flatten("embedding", params.embedding)
    assert flat["embedding.model_name"] == params.embedding.model_name
    assert all(key.startswith("embedding.") for key in flat)


def test_unknown_key_fails(tmp_path):
    broken = PARAMS_FILE.read_text().replace("batch_size:", "batch_sise:")
    path = tmp_path / "params.yaml"
    path.write_text(broken)
    with pytest.raises(TypeError):
        load_params(path)


def test_another_schema_can_be_named_by_the_caller_or_the_environment(monkeypatch):
    from embedding_service.config import SCHEMA_ENV

    assert load_params().databricks.schema == "embedding_service"
    assert load_params(schema="embedding_service_dev").databricks.schema == "embedding_service_dev"
    monkeypatch.setenv(SCHEMA_ENV, "from_the_shell")
    assert load_params().databricks.schema == "from_the_shell"
    # The caller knows better than the shell it was started from.
    assert load_params(schema="named").databricks.schema == "named"
    # Only the schema moves: the tables keep their names.
    assert load_params().databricks.products_table == "products"
