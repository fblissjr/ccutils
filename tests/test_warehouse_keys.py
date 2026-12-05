# path-privacy: skip-file -- generic placeholder paths only
"""Key formulas of warehouse 2.0: one definition, two forms.

Every dimension loader and every fact computes its keys from
`ccutils.warehouse.keys` (docs/WAREHOUSE.md, "Rules for adding to it", rule 2). If the Python and
SQL forms disagreed, or a key were built from part of an identity, two tables
would name the same thing differently and nothing downstream would notice.
"""

import duckdb
import pytest

from ccutils.warehouse import keys


@pytest.fixture
def conn():
    c = duckdb.connect(":memory:")
    yield c
    c.close()


class TestTwoFormsAgree:
    """Deleting this lets the SQL form drift from the Python one: a fact
    keyed in SQL would stop joining a dimension row keyed in Python."""

    @pytest.mark.parametrize("entity, parts", [
        ("session", ("box-a", "claude_code", "-Users-dev-proj/0a1b")),
        ("session", ("box-a", "antigravity", "5d0c2f6e-0000-4000-8000-000000000001")),
        ("unit", ("box-a", "claude_code", "transcript", "-Users-dev-proj/0a1b/subagents/agent-ab12")),
        ("workspace", ("box-b", "/Users/dev/proj with space/sub|dir")),
        ("tool", ("antigravity", "run_command")),
        ("model", ("antigravity/enum:1018",)),
    ])
    def test_python_equals_sql(self, conn, entity, parts):
        sql = keys.key_sql(entity, *("?" for _ in parts))
        assert conn.execute(f"SELECT {sql}", list(parts)).fetchone()[0] == keys.key(entity, *parts)

    def test_named_helpers_use_the_same_formula(self, conn):
        got = conn.execute(
            f"SELECT {keys.session_key_sql('?', '?', '?')}", ["box-a", "claude_code", "p/s"]
        ).fetchone()[0]
        assert got == keys.session_key("box-a", "claude_code", "p/s")
        event = conn.execute(f"SELECT {keys.event_key_sql('?', '?')}", [got, "L12.0"]).fetchone()[0]
        assert event == keys.event_key(got, "L12.0")


class TestWholeIdentity:
    """Deleting this lets a key be shortened to the part that looks unique:
    two machines, two harnesses or two entities would share a key."""

    def test_every_part_changes_the_key(self):
        base = keys.session_key("box-a", "claude_code", "p/s")
        assert keys.session_key("box-b", "claude_code", "p/s") != base
        assert keys.session_key("box-a", "antigravity", "p/s") != base
        assert keys.session_key("box-a", "claude_code", "p/t") != base

    def test_the_entity_is_part_of_the_key(self):
        assert keys.key("tool", "a", "b") != keys.key("model", "a", "b")

    def test_parts_do_not_run_together(self):
        assert keys.key("workspace", "ab", "c") != keys.key("workspace", "a", "bc")


class TestAbsentIsNotAValue:
    """Deleting this lets a missing parent id hash to a real-looking key: a
    session with no stated parent would point at a session that never was."""

    def test_python_form_returns_none(self):
        assert keys.session_key("box-a", "claude_code", None) is None

    def test_sql_form_returns_null(self, conn):
        sql = keys.session_key_sql("?", "?", "CAST(NULL AS VARCHAR)")
        assert conn.execute(f"SELECT {sql}", ["box-a", "claude_code"]).fetchone()[0] is None


class TestDateAndTimeKeys:
    """Deleting this lets the calendar keys drift from dim_date / dim_time."""

    def test_keys_are_utc_integers(self, conn):
        row = conn.execute(
            f"SELECT {keys.date_key_sql('t')}, {keys.time_key_sql('t')} "
            "FROM (SELECT TIMESTAMP '2026-03-04 05:06:07' AS t)"
        ).fetchone()
        assert row == (20260304, 506)

    def test_no_time_no_key(self, conn):
        row = conn.execute(
            f"SELECT {keys.date_key_sql('t')}, {keys.time_key_sql('t')} "
            "FROM (SELECT CAST(NULL AS TIMESTAMP) AS t)"
        ).fetchone()
        assert row == (None, None)


class TestUtcTimestamps:
    """Deleting this lets a time with a stated offset be stored as its wall
    time, or lets a build's times depend on the machine's time zone."""

    @pytest.mark.parametrize("text, expected", [
        ("2026-05-06T07:00:01.500Z", "2026-05-06 07:00:01.5"),
        ("2026-05-06T09:00:01.500+02:00", "2026-05-06 07:00:01.5"),
        ("2026-05-06T00:00:01-0700", "2026-05-06 07:00:01"),
        ("2026-05-06T07:00:01", "2026-05-06 07:00:01"),
        ("not a time", None),
        (None, None),
    ])
    def test_offsets_are_honoured_and_none_means_utc(self, conn, text, expected):
        conn.execute("SET TimeZone = 'Asia/Tokyo'")
        got = conn.execute(
            f"SELECT CAST({keys.utc_timestamp_sql('x')} AS VARCHAR) FROM (SELECT CAST(? AS VARCHAR) AS x)", [text]
        ).fetchone()[0]
        assert got == expected


class TestRemotesCarryNoCredential:
    """Deleting this lets the two harnesses strip a remote differently: a
    token one of them keeps would reach the warehouse."""

    @pytest.mark.parametrize("remote", [
        "https://dev:s3cret@git.example.com/team/proj.git",
        "https://ghp_tokenonly@git.example.com/team/proj",
        "ssh://git@git.example.com:2222/team/proj.git",
        "git@git.example.com:team/proj.git",
        "https://git.example.com/team/proj",
        "  https://dev:pw@git.example.com/a/b  ",
        "/srv/git/proj.git",
        "https://dev:s3cret@x@git.example.com/team/proj.git",
        "https://dev:s3c/ret@git.example.com/team/proj.git",
        "dev:s3cret@git.example.com:team/proj.git",
        "https://dev:123?s3cret@git.example.com/team/proj.git",
        "https://s3c#ret@git.example.com/team/proj.git",
        "https://[::1]:8080/team/proj",
        "~/repos/a@b.git",
    ])
    def test_sql_equals_python_and_nothing_before_the_at_survives(self, conn, remote):
        from ccutils.parsers.claude_code.git_observe import sanitize_remote

        got = conn.execute(f"SELECT {keys.sanitize_remote_sql('r')} FROM (SELECT ? AS r)", [remote]).fetchone()[0]
        assert got == sanitize_remote(remote)
        assert got is None or not any(s in got for s in ("s3c", "ghp_tokenonly", "pw@", "x@"))
