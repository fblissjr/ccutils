"""The shared vocabulary of warehouse 2.0: tool categories in two forms."""

import duckdb
import pytest

from ccutils.warehouse import vocab


@pytest.fixture(scope="module")
def conn():
    c = duckdb.connect(":memory:")
    yield c
    c.close()


def _cases():
    for harness, tools in vocab._TOOLS.items():
        for name in tools:
            yield harness, name
            yield harness, name.upper()
    yield vocab.CLAUDE_CODE, "mcp__server__do_thing"
    yield vocab.ANTIGRAVITY, "mcp_server_do_thing"
    yield vocab.ANTIGRAVITY, "Read"          # another harness's name is not this one's
    yield vocab.CLAUDE_CODE, "run_command"
    yield "some-other-harness", "Read"
    yield vocab.CLAUDE_CODE, "never-seen-before"


class TestCategoryFormsAgree:
    """Deleting this lets `dim_tool.tool_category` (SQL) drift from the Python
    form: the same tool would be two categories depending on who asked."""

    def test_sql_equals_python_for_every_listed_tool(self, conn):
        sql = vocab.tool_category_sql("?", "?")
        for harness, name in _cases():
            got = conn.execute(f"SELECT {sql}", _params(sql, harness, name)).fetchone()[0]
            assert got == vocab.tool_category(harness, name), (harness, name)

    def test_every_category_is_a_declared_one(self):
        for tools in vocab._TOOLS.values():
            assert set(tools.values()) <= set(vocab.TOOL_CATEGORIES)

    def test_an_unlisted_tool_is_other_never_null(self, conn):
        assert vocab.tool_category(vocab.CLAUDE_CODE, "never-seen-before") == "other"
        assert vocab.tool_category("some-other-harness", "Read") == "other"


class TestSpawnTools:
    """Deleting this lets a spawn tool be renamed in one harness's list and
    silently stop marking delegations."""

    def test_each_spawn_tool_is_a_delegate_tool(self):
        for harness, tools in vocab.SPAWN_TOOLS.items():
            for name in tools:
                assert vocab.tool_category(harness, name) == "delegate", (harness, name)

    def test_the_predicate_is_per_harness(self, conn):
        sql = vocab.is_spawn_tool_sql("h", "t")
        rows = conn.execute(
            f"SELECT h, t, {sql} FROM (VALUES ('claude_code', 'Agent'), ('claude_code', 'invoke_subagent'), "
            "('antigravity', 'invoke_subagent'), ('antigravity', 'Agent')) AS v(h, t) ORDER BY 1, 2").fetchall()
        assert rows == [("antigravity", "Agent", False), ("antigravity", "invoke_subagent", True),
                        ("claude_code", "Agent", True), ("claude_code", "invoke_subagent", False)]


def _params(sql: str, harness: str, name: str) -> list[str]:
    """The expression mentions its two arguments many times, alternately."""
    return [harness, name] * (sql.count("?") // 2)
