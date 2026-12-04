import pandas as pd

from embedding_service.lineage import (
    content_sha256,
    file_sha256,
    library_versions,
    read_json,
    write_json,
)


def frame() -> pd.DataFrame:
    return pd.DataFrame({"product_id": ["1", "2"], "name": ["Top", "Dress"]})


def test_content_hash_is_stable():
    assert content_sha256(frame()) == content_sha256(frame())


def test_content_hash_changes_with_values():
    changed = frame()
    changed.loc[1, "name"] = "Skirt"
    assert content_sha256(changed) != content_sha256(frame())


def test_content_hash_changes_with_row_order():
    assert content_sha256(frame().iloc[::-1]) != content_sha256(frame())


def test_content_hash_changes_with_column_names():
    assert content_sha256(frame().rename(columns={"name": "title"})) != content_sha256(frame())


def test_file_hash_matches_known_value(tmp_path):
    path = tmp_path / "file.txt"
    path.write_bytes(b"abc")
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert file_sha256(path) == expected


def test_json_round_trip(tmp_path):
    path = tmp_path / "manifest.json"
    write_json(path, {"b": 1, "a": {"c": 2}})
    assert read_json(path) == {"a": {"c": 2}, "b": 1}


def test_library_versions_are_reported():
    versions = library_versions()
    assert versions["sentence-transformers"]
    assert versions["mlflow"]
