"""The Databricks workspace, as far as this project uses it.

Three things: names in Unity Catalog (catalog.schema.object), files in a
volume, and SQL statements sent to the SQL warehouse of the workspace.

Which workspace and which sign-in comes from the Databricks CLI profile named
in DATABRICKS_CONFIG_PROFILE (see "make dbx-products"); nothing is stored here.

Run one statement with: uv run python -m embedding_service.lakehouse "SELECT 1"
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound, OperationFailed
from databricks.sdk.service.catalog import VolumeType
from databricks.sdk.service.compute import Environment
from databricks.sdk.service.jobs import JobEnvironment, SparkPythonTask, SubmitTask
from databricks.sdk.service.sql import StatementState
from databricks.sdk.service.workspace import ImportFormat

WAITING = (StatementState.PENDING, StatementState.RUNNING)

# The folder in the user's part of the workspace that project files are copied to.
WORKSPACE_FOLDER = "embedding-service"


def marked_json(logs: str, marker: str) -> dict[str, Any] | None:
    """The result a remote script printed: the last line that starts with the marker."""
    for line in reversed(logs.splitlines()):
        if line.startswith(marker):
            return json.loads(line[len(marker) :])
    return None


@dataclass(frozen=True)
class Result:
    columns: list[str]
    rows: list[list[str | None]]


@dataclass(frozen=True)
class RemoteRun:
    """How one run on serverless compute ended, and where its time went."""

    state: str
    logs: str
    error: str
    queue_seconds: float
    setup_seconds: float
    execution_seconds: float

    def summary(self) -> str:
        return (
            f"Run: {self.state} (queue {self.queue_seconds:.0f}s, "
            f"setup {self.setup_seconds:.0f}s, execution {self.execution_seconds:.0f}s)"
        )


class Lakehouse:
    """The calls this project makes to a workspace, behind one small surface."""

    def __init__(self, client: WorkspaceClient | None = None, warehouse_id: str | None = None):
        self.client = client or WorkspaceClient()
        self._warehouse_id = warehouse_id or os.environ.get("DATABRICKS_WAREHOUSE_ID")

    @property
    def warehouse_id(self) -> str:
        """The SQL warehouse statements run on: the named one, or the first."""
        if not self._warehouse_id:
            warehouses = list(self.client.warehouses.list())
            if not warehouses:
                raise RuntimeError("The workspace has no SQL warehouse.")
            self._warehouse_id = warehouses[0].id
        return self._warehouse_id

    def sql(self, statement: str) -> Result:
        """Run one statement and return its rows (the first chunk: small results).

        A stopped warehouse starts on the first statement; until it runs, the
        statement is PENDING, so the state is asked again every two seconds.
        """
        api = self.client.statement_execution
        response = api.execute_statement(
            statement=statement, warehouse_id=self.warehouse_id, wait_timeout="30s"
        )
        while response.status.state in WAITING:
            time.sleep(2)
            response = api.get_statement(response.statement_id)
        if response.status.state != StatementState.SUCCEEDED:
            error = response.status.error
            reason = error.message if error else response.status.state.value
            raise RuntimeError(f"The statement failed: {reason}")
        schema = response.manifest.schema if response.manifest else None
        columns = [column.name for column in (schema.columns or [])] if schema else []
        rows = (response.result.data_array or []) if response.result else []
        return Result(columns=columns, rows=rows)

    def ensure_schema(self, catalog: str, schema: str, comment: str) -> bool:
        """Create the schema if it is not there; True if it was created."""
        try:
            self.client.schemas.get(f"{catalog}.{schema}")
            return False
        except NotFound:
            self.client.schemas.create(name=schema, catalog_name=catalog, comment=comment)
            return True

    def ensure_volume(self, catalog: str, schema: str, volume: str, comment: str) -> bool:
        """Create the managed volume if it is not there; True if it was created."""
        try:
            self.client.volumes.read(f"{catalog}.{schema}.{volume}")
            return False
        except NotFound:
            self.client.volumes.create(
                catalog_name=catalog,
                schema_name=schema,
                name=volume,
                volume_type=VolumeType.MANAGED,
                comment=comment,
            )
            return True

    def upload(self, file: Path, volume_path: str) -> None:
        """Copy a local file to a path in a volume (/Volumes/catalog/schema/volume/...)."""
        with file.open("rb") as handle:
            self.client.files.upload(volume_path, handle, overwrite=True)

    def read_file(self, volume_path: str) -> bytes | None:
        """The content of a file in a volume, or None if it is not there."""
        try:
            return self.client.files.download(volume_path).contents.read()
        except NotFound:
            return None

    def copy_to_workspace(self, files: Iterable[Path]) -> str:
        """Copy project files to the user's folder in the workspace; return the folder.

        The compute cannot see the laptop: what a run needs has to be in the
        workspace first. Paths are kept as they are in the repository, so the
        code finds its files there as it does here. Empty files (an empty
        __init__.py) are left out: Python does not need them, the API refuses them.
        """
        root = f"/Workspace/Users/{self.client.current_user.me().user_name}/{WORKSPACE_FOLDER}"
        folders: set[str] = set()
        for file in files:
            content = file.read_bytes()
            if not content:
                continue
            target = f"{root}/{file.as_posix()}"
            folder = target.rsplit("/", 1)[0]
            if folder not in folders:
                self.client.workspace.mkdirs(folder)
                folders.add(folder)
            self.client.workspace.upload(target, content, format=ImportFormat.AUTO, overwrite=True)
        return root

    def run_python_file(
        self,
        file: Path,
        parameters: list[str],
        environment_version: str,
        dependencies: Iterable[str] = (),
        ship: Iterable[Path] = (),
        on_start: Callable[[str], None] = lambda url: None,
    ) -> RemoteRun:
        """Run one Python file on serverless compute and wait for it to end.

        A one-time run: no job is created, nothing is scheduled. The file and
        the files in "ship" are copied to the workspace first; "{root}" in a
        parameter becomes the folder they were copied to. "dependencies" are
        lines as in a requirements.txt, installed before the file starts.
        """
        root = self.copy_to_workspace([file, *ship])
        target = f"{root}/{file.as_posix()}"
        parameters = [parameter.replace("{root}", root) for parameter in parameters]

        # No cluster is named: a task with an "environment" runs on serverless
        # compute. The environment version fixes Python and the libraries that
        # are already there; the dependencies are added on top.
        waiter = self.client.jobs.submit(
            run_name=f"embedding-service: {file.name}",
            tasks=[
                SubmitTask(
                    task_key="main",
                    spark_python_task=SparkPythonTask(python_file=target, parameters=parameters),
                    environment_key="default",
                )
            ],
            environments=[
                JobEnvironment(
                    environment_key="default",
                    spec=Environment(
                        environment_version=environment_version,
                        dependencies=list(dependencies) or None,
                    ),
                )
            ],
        )
        on_start(self.client.jobs.get_run(waiter.run_id).run_page_url or "")
        try:
            run = waiter.result(timeout=timedelta(minutes=30))
        except OperationFailed:
            run = self.client.jobs.get_run(waiter.run_id)

        task = run.tasks[0]
        output = self.client.jobs.get_run_output(task.run_id)
        state = run.state.result_state.value if run.state and run.state.result_state else "UNKNOWN"
        return RemoteRun(
            state=state,
            logs=output.logs or "",
            error="\n".join(part for part in (output.error, output.error_trace) if part),
            queue_seconds=(task.queue_duration or 0) / 1000,
            setup_seconds=(task.setup_duration or 0) / 1000,
            execution_seconds=(task.execution_duration or 0) / 1000,
        )

    def table_exists(self, table: str) -> bool:
        return bool(self.client.tables.exists(table).table_exists)

    def table_properties(self, table: str) -> dict[str, str]:
        """The properties of a table, asked from Unity Catalog: no warehouse needed."""
        return dict(self.client.tables.get(table).properties or {})

    def table_property(self, table: str, key: str) -> str | None:
        """The value of one table property, or None if the table does not have it."""
        result = self.sql(f"SHOW TBLPROPERTIES {table}")
        return dict((row[0], row[1]) for row in result.rows).get(key)


def format_rows(result: Result, width: int = 48) -> str:
    """The rows as aligned text; long cells are cut so a row stays on one line."""

    def cell(value: str | None) -> str:
        text = "" if value is None else str(value).replace("\n", " ")
        return text if len(text) <= width else text[: width - 1] + "…"

    table = [[cell(value) for value in row] for row in [result.columns, *result.rows]]
    widths = [max(len(row[i]) for row in table) for i in range(len(result.columns))]
    lines = ["  ".join(value.ljust(widths[i]) for i, value in enumerate(row)) for row in table]
    return "\n".join(line.rstrip() for line in lines)


def main() -> None:
    statement = " ".join(sys.argv[1:]) or os.environ.get("SQL_STATEMENT", "")
    if not statement.strip():
        raise SystemExit('No statement. Example: make dbx-sql Q="SELECT 1"')
    try:
        result = Lakehouse().sql(statement)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    print(format_rows(result) if result.columns else "Done.")
    if result.columns:
        print(f"({len(result.rows)} rows)")


if __name__ == "__main__":
    main()
