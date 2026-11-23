"""Every SQL statement the tracked docs show a reader binds against the DDL.

A recipe is an instruction an agent copies, and nothing else connects it to
the schema. An empty warehouse is enough: DuckDB binds every table and column
name before it looks at a row, so a recipe naming something that is not there
fails here whatever the data holds. What this cannot see is a recipe that
still binds and now means something else; that stays a review job.

Delete this and the docs drift from the schema one rename at a time.
"""

import re
from pathlib import Path

import duckdb
import pytest

from ccutils.warehouse import ddl

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "docs" / "WAREHOUSE.md"
# Every tracked document that shows SQL to copy.
RECIPE_FILES = [DOC, REPO / "README.md"]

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


def test_the_document_has_recipes_to_check():
    """Non-vacuity: a moved file or a changed fence would leave nothing to run."""
    assert len(sql_statements(DOC.read_text())) >= 8


@pytest.mark.parametrize("statement", _all_statements())
def test_recipe_binds_against_the_warehouse_schema(warehouse, statement):
    try:
        warehouse.execute(statement).fetchall()
    except duckdb.Error as exc:
        pytest.fail(f"{type(exc).__name__}: {exc}\n\n{statement}")


def test_the_check_sees_a_broken_recipe(warehouse):
    """The oracle can fail: a recipe naming a column that is not there is caught."""
    (statement,) = sql_statements("```sql\nSELECT project_key FROM dim_session;\n```\n")
    with pytest.raises(duckdb.BinderException):
        warehouse.execute(statement)
