"""Every SQL statement the tracked docs show a reader binds against the DDL.

A recipe is an instruction an agent copies, and nothing else connects it to
the schema. An empty warehouse is enough: DuckDB binds every table and column
name before it looks at a row, so a recipe naming something that is not there
fails here whatever the data holds. What this cannot see is a recipe that
still binds and now means something else; that stays a review job.

A recipe that reads the lake (`~/.ccutils/lake`) runs against a lake this
module writes with `ccutils lake antigravity` from a fixture store, so it
binds the lake's columns on any machine. It once read the developer's real
lake through the default path and passed only where one existed.

Delete this and the docs drift from the schema one rename at a time.
"""

import re
from pathlib import Path

import duckdb
import pytest
from click.testing import CliRunner

from ccutils.cli import cli
from ccutils.warehouse import ddl

from helpers_antigravity import make_gemini_home, unlock

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "WAREHOUSE.md"
# Every tracked document that shows SQL to copy.
RECIPE_FILES = [DOC, REPO / "README.md"]

DEFAULT_LAKE = "~/.ccutils/lake"
_SQL_BLOCK = re.compile(r"^```sql\n(.*?)^```", re.M | re.S)


def sql_statements(markdown: str) -> list[str]:
    """Each statement of each ```sql block, comments dropped.

    Comments go before the split because a recipe's trailing comment may
    hold a semicolon. No recipe carries `--` inside a string literal; if one
    ever does, it fails loudly here as a parse error rather than slipping by.
    """
    statements = []
    for block in _SQL_BLOCK.findall(markdown):
        code = "\n".join(line.split("--", 1)[0] for line in block.splitlines())
        statements += [s.strip() for s in code.split(";") if s.strip()]
    return statements


def _all_statements() -> list:
    return [pytest.param(statement, id=f"{path.name}:{i}")
            for path in RECIPE_FILES for i, statement in enumerate(sql_statements(path.read_text()))]


@pytest.fixture(scope="module")
def warehouse():
    conn = ddl.open_warehouse(":memory:")
    yield conn
    conn.close()


@pytest.fixture(scope="module")
def lake(tmp_path_factory):
    """A lake written by the real command from a fixture Antigravity store."""
    base = tmp_path_factory.mktemp("recipe-lake")
    home = make_gemini_home(base / "gemini")
    try:
        result = CliRunner().invoke(cli, [
            "lake", "antigravity", "-o", str(base / "lake"), "--source", str(home.root), "--machine", "m1"])
        assert result.exit_code == 0, result.output
    finally:
        home.close()
        unlock(home)
    return base / "lake"


def test_the_document_has_recipes_to_check():
    """Non-vacuity: a moved file or a changed fence would leave nothing to run."""
    assert len(sql_statements(DOC.read_text())) >= 8


@pytest.mark.parametrize("statement", _all_statements())
def test_recipe_binds_against_the_warehouse_schema(warehouse, lake, statement):
    statement = statement.replace(DEFAULT_LAKE, lake.as_posix())
    try:
        warehouse.execute(statement).fetchall()
    except duckdb.Error as exc:
        pytest.fail(f"{type(exc).__name__}: {exc}\n\n{statement}")


def test_a_lake_recipe_reads_the_fixture_lake(warehouse, lake):
    """Non-vacuity for the substitution: the lake recipe finds rows, not an empty glob."""
    (statement,) = [s for s in _all_statements() if DEFAULT_LAKE in s.values[0]]
    rows = warehouse.execute(statement.values[0].replace(DEFAULT_LAKE, lake.as_posix())).fetchall()
    assert rows


def test_the_check_sees_a_broken_recipe(warehouse):
    """The oracle can fail: a recipe naming a column that is not there is caught."""
    (statement,) = sql_statements("```sql\nSELECT project_key FROM dim_session;\n```\n")
    with pytest.raises(duckdb.BinderException):
        warehouse.execute(statement)
