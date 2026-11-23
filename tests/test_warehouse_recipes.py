"""Every SQL statement docs/WAREHOUSE_V2.md shows a reader binds against the DDL.

The same check `tests/test_query_recipes.py` makes for the v1 warehouse, and
for the same reason: a recipe is an instruction an agent copies, and nothing
else connects it to the schema. An empty warehouse is enough, since DuckDB
binds every name before it looks at a row.

Delete this and the document drifts from the schema one rename at a time.
"""

from pathlib import Path

import duckdb
import pytest

from ccutils.warehouse import ddl
from test_query_recipes import sql_statements

DOC = Path(__file__).resolve().parents[1] / "docs" / "WAREHOUSE_V2.md"


@pytest.fixture(scope="module")
def warehouse():
    conn = ddl.open_warehouse(":memory:")
    yield conn
    conn.close()


def test_the_document_has_recipes_to_check():
    """Non-vacuity: a moved file or a changed fence would leave nothing to run."""
    assert len(sql_statements(DOC.read_text())) >= 8


@pytest.mark.parametrize("statement", sql_statements(DOC.read_text()))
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
