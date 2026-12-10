import json
from pathlib import Path

import pytest
from botocore.exceptions import ClientError
from conftest import FakeS3, release_manifest

from embedding_service import release
from embedding_service.release import (
    ReleaseExists,
    fetch_release,
    publish_release,
    release_location,
    released_location,
)


def test_a_version_is_a_folder_below_the_store() -> None:
    location = release_location("s3://models/releases/", "classifier", "3")

    assert (location.bucket, location.prefix) == ("models", "releases/classifier/3")
    assert location.key("release.json") == "releases/classifier/3/release.json"
    assert location.uri == "s3://models/releases/classifier/3"


def test_a_store_without_a_folder_puts_versions_at_the_top_of_the_bucket() -> None:
    assert release_location("s3://models", "classifier", "3").prefix == "classifier/3"


@pytest.mark.parametrize("store", ["/tmp/models", "https://models/releases", "s3://"])
def test_a_store_that_is_not_in_s3_is_refused(store: str) -> None:
    with pytest.raises(ValueError, match="s3://<bucket>/<folder>"):
        release_location(store, "classifier", "3")


def test_without_a_store_the_registry_is_used() -> None:
    assert released_location() is None


def test_a_store_needs_a_version_number(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(release.MODEL_STORE_ENV, "s3://models/releases")

    with pytest.raises(RuntimeError, match="MODEL_VERSION is required"):
        released_location()


def test_store_and_version_name_one_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(release.MODEL_STORE_ENV, "s3://models/releases")
    monkeypatch.setenv(release.MODEL_VERSION_ENV, "4")

    assert released_location().uri == "s3://models/releases/product-category-classifier/4"


def test_a_published_release_comes_back_as_it_went_in(
    fake_s3: FakeS3, release_folder: Path, tmp_path: Path
) -> None:
    location = release_location("s3://models/releases", "classifier", "3")
    manifest = release_manifest(release_folder)

    assert publish_release(fake_s3, location, release_folder, manifest) is True
    fetched = fetch_release(fake_s3, location, tmp_path / "copy")

    assert fetched["tags"] == {"catalog_run_id": "run-1"}
    assert release.describe_files(tmp_path / "copy") == manifest["files"]


def test_the_manifest_is_written_after_the_files(fake_s3: FakeS3, release_folder: Path) -> None:
    location = release_location("s3://models/releases", "classifier", "3")
    written: list[str] = []
    fake_s3.upload_file = lambda Filename, Bucket, Key: written.append(Key)
    put_object = fake_s3.put_object
    fake_s3.put_object = lambda **call: (written.append(call["Key"]), put_object(**call))

    publish_release(fake_s3, location, release_folder, release_manifest(release_folder))

    assert written[-1] == location.key("release.json")
    assert len(written) == 6


def test_publishing_the_same_content_again_changes_nothing(
    fake_s3: FakeS3, published: release.ReleaseLocation, release_folder: Path
) -> None:
    manifest = release_manifest(release_folder)

    assert publish_release(fake_s3, published, release_folder, manifest) is False
    assert fake_s3.uploads == []


def test_other_content_for_a_published_version_is_refused(
    fake_s3: FakeS3, published: release.ReleaseLocation, release_folder: Path
) -> None:
    before = dict(fake_s3.objects)
    (release_folder / "classifier" / "model.skops").write_bytes(b"other weights")

    with pytest.raises(ReleaseExists, match="never overwritten"):
        publish_release(fake_s3, published, release_folder, release_manifest(release_folder))

    assert fake_s3.objects == before


def test_of_two_publishes_at_the_same_moment_the_second_is_refused(
    fake_s3: FakeS3, published: release.ReleaseLocation, release_folder: Path
) -> None:
    """The other publish writes its manifest after this one looked for it."""
    (release_folder / "classifier" / "model.skops").write_bytes(b"other weights")
    get_object = fake_s3.get_object
    looked: list[str] = []

    def not_there_at_first(**call: str) -> dict:
        looked.append(call["Key"])
        if len(looked) == 1:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return get_object(**call)

    fake_s3.get_object = not_there_at_first

    with pytest.raises(ReleaseExists):
        publish_release(fake_s3, published, release_folder, release_manifest(release_folder))


def test_one_part_of_a_release_can_be_fetched_alone(
    fake_s3: FakeS3, published: release.ReleaseLocation, tmp_path: Path
) -> None:
    copy = tmp_path / "copy"
    fetch_release(fake_s3, published, copy, part="classifier")

    assert sorted(path.name for path in copy.rglob("*") if path.is_file()) == [
        "MLmodel",
        "model.skops",
    ]


def test_a_file_that_was_changed_in_the_store_is_refused(
    fake_s3: FakeS3, published: release.ReleaseLocation, tmp_path: Path
) -> None:
    fake_s3.objects[("models", published.key("classifier/model.skops"))] = b"swapped"

    with pytest.raises(RuntimeError, match="model.skops does not match release.json"):
        fetch_release(fake_s3, published, tmp_path)


def test_a_version_that_was_not_published_is_an_error(fake_s3: FakeS3, tmp_path: Path) -> None:
    location = release_location("s3://models/releases", "classifier", "9")

    with pytest.raises(RuntimeError, match="publish the version first"):
        fetch_release(fake_s3, location, tmp_path)


def test_an_error_that_is_not_a_missing_object_is_not_hidden(
    fake_s3: FakeS3, published: release.ReleaseLocation, tmp_path: Path
) -> None:
    def denied(**call: str) -> dict:
        raise ClientError({"Error": {"Code": "AccessDenied"}}, "GetObject")

    fake_s3.get_object = denied

    with pytest.raises(ClientError, match="AccessDenied"):
        fetch_release(fake_s3, published, tmp_path)


def test_a_release_in_another_format_is_refused(
    fake_s3: FakeS3, published: release.ReleaseLocation, tmp_path: Path
) -> None:
    key = ("models", published.key("release.json"))
    fake_s3.objects[key] = json.dumps({**json.loads(fake_s3.objects[key]), "format": 2}).encode()

    with pytest.raises(RuntimeError, match="reads format 1"):
        fetch_release(fake_s3, published, tmp_path)


def test_a_manifest_cannot_name_a_file_outside_the_release(
    fake_s3: FakeS3, published: release.ReleaseLocation, tmp_path: Path
) -> None:
    key = ("models", published.key("release.json"))
    manifest = json.loads(fake_s3.objects[key])
    manifest["files"]["../outside"] = {"bytes": 1, "sha256": "0"}
    fake_s3.objects[key] = json.dumps(manifest).encode()

    with pytest.raises(RuntimeError, match="not a path inside the release"):
        fetch_release(fake_s3, published, tmp_path / "copy")


def test_the_check_before_a_deploy_passes_for_a_published_version(
    fake_s3: FakeS3,
    published: release.ReleaseLocation,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from embedding_service.pipeline import published as check

    monkeypatch.setattr(check, "s3_client", lambda: fake_s3)
    monkeypatch.setattr(check, "release_location", lambda store, name, version: published)
    monkeypatch.setattr(
        "sys.argv", ["published", "--store", "s3://models/releases", "--version", "3"]
    )

    check.main()

    assert "is published" in capsys.readouterr().out


def test_the_check_before_a_deploy_stops_for_a_version_that_is_not_there(
    fake_s3: FakeS3, monkeypatch: pytest.MonkeyPatch
) -> None:
    from embedding_service.pipeline import published as check

    monkeypatch.setattr(check, "s3_client", lambda: fake_s3)
    monkeypatch.setattr(
        "sys.argv", ["published", "--store", "s3://models/releases", "--version", "9"]
    )

    with pytest.raises(SystemExit, match="make publish VERSION=9"):
        check.main()
