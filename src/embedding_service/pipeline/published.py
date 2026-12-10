"""Check that a model version is published, before a deploy names it.

A deploy only writes a version number into the release. If the folder of that
version is not in the store, every new pod stops at startup, and the deploy
finds out by waiting for pods that never become ready. This asks the store
the same question first and answers within a second.

Run with:
    uv run python -m embedding_service.pipeline.published \
        --store s3://<bucket>/releases --version 4
"""

from __future__ import annotations

import argparse

from embedding_service.config import load_params
from embedding_service.release import read_manifest, release_location, s3_client


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--store", required=True, help="s3://<bucket>/<folder>")
    parser.add_argument("--version", required=True, help="version number")
    args = parser.parse_args()

    name = load_params().mlflow.registered_model_name
    location = release_location(args.store, name, args.version)
    manifest = read_manifest(s3_client(), location)
    if manifest is None:
        raise SystemExit(
            f"{name} version {args.version} is not published ({location.uri}): "
            f'run "make publish VERSION={args.version}" first.'
        )
    print(f"{name} version {args.version} is published: {len(manifest['files'])} files")


if __name__ == "__main__":
    main()
