"""Named SQL statements packaged alongside the code, executed by the native drivers."""

from pathlib import Path


def identifier(name: str) -> str:
    """Only plain contract identifiers may be substituted into SQL templates."""
    if not name.isascii() or not name.isidentifier():
        raise ValueError(f"Invalid SQL identifier: {name!r}")
    return name


def _load(filename: str) -> dict[str, str]:
    queries = {}
    text = (Path(__file__).parent / filename).read_text(encoding="utf-8")
    for block in text.split("-- name: ")[1:]:
        name, query = block.split("\n", 1)
        if name in queries or not query.strip():
            raise ValueError(f"Duplicate or empty query {name} in {filename}")
        queries[name] = query.strip().removesuffix(";")
    return queries


sqlite = _load("sqlite/queries.sql")
schema = _load("sqlite/schema.sql")
duckdb = _load("duckdb/queries.sql")
ledger = _load("ledger.sql")


def _expressions(filename: str) -> dict[str, str]:
    # Standalone SELECTs let SQLFluff parse each expression in its own dialect.
    return {name: sql.removeprefix("SELECT ") for name, sql in _load(filename).items()}


duckdb_revision = _expressions("duckdb/revision.sql")
databricks_revision = _expressions("databricks/revision.sql")
