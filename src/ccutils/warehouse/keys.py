"""Surrogate key formulas, each defined once in a Python and a SQL form.

A key is the md5 of an entity name and every part of the entity's identity,
joined by a unit separator. Loaders and facts compute keys inline from these
helpers and never look one up in a dimension (docs/WAREHOUSE.md, "Rules for adding
to it", rule 2); `tests/test_warehouse_keys.py` holds the two forms equal.

A missing part gives no key, in both forms: SQL `||` propagates NULL and the
Python form returns None. A session that states no parent has a NULL
`parent_session_key`, never the hash of an empty string.
"""

from __future__ import annotations

import hashlib

SEP = "\x1f"
_SEP_SQL = "chr(31)"


def key(entity: str, *parts: str | None) -> str | None:
    """Python form. None when any part is None."""
    if any(p is None for p in parts):
        return None
    return hashlib.md5(SEP.join((entity, *parts)).encode("utf-8")).hexdigest()  # type: ignore[arg-type]


def key_sql(entity: str, *exprs: str) -> str:
    """SQL form over VARCHAR expressions. NULL when any expression is NULL."""
    if not entity.isidentifier():
        raise ValueError(f"not an entity name: {entity!r}")
    joined = f" || {_SEP_SQL} || ".join(f"CAST({e} AS VARCHAR)" for e in exprs)
    return f"md5('{entity}' || {_SEP_SQL} || {joined})"


def unit_key(machine, harness, unit_kind, unit_id):
    return key("unit", machine, harness, unit_kind, unit_id)


def unit_key_sql(machine: str, harness: str, unit_kind: str, unit_id: str) -> str:
    return key_sql("unit", machine, harness, unit_kind, unit_id)


def session_key(machine, harness, native_id):
    return key("session", machine, harness, native_id)


def session_key_sql(machine: str, harness: str, native_id: str) -> str:
    return key_sql("session", machine, harness, native_id)


def event_key(session_key_value, native_event_id):
    return key("event", session_key_value, native_event_id)


def event_key_sql(session_key_expr: str, native_event_id: str) -> str:
    return key_sql("event", session_key_expr, native_event_id)


def turn_key_sql(session_key_expr: str, turn_id: str) -> str:
    return key_sql("turn", session_key_expr, turn_id)


def usage_key_sql(session_key_expr: str, native_usage_id: str) -> str:
    return key_sql("usage", session_key_expr, native_usage_id)


def workspace_key(machine, path):
    return key("workspace", machine, path)


def workspace_key_sql(machine: str, path: str) -> str:
    return key_sql("workspace", machine, path)


def session_workspace_key_sql(session_key_expr: str, workspace_key_expr: str) -> str:
    return key_sql("session_workspace", session_key_expr, workspace_key_expr)


def tool_key_sql(harness: str, tool_name: str) -> str:
    return key_sql("tool", harness, tool_name)


def model_key_sql(model_ref: str) -> str:
    return key_sql("model", model_ref)


def project_key_sql(project_name: str) -> str:
    return key_sql("project", project_name)


def date_key_sql(ts: str) -> str:
    """YYYYMMDD of a UTC timestamp expression, the integer `dim_date` is keyed on."""
    return f"CAST(strftime({ts}, '%Y%m%d') AS INTEGER)"


def time_key_sql(ts: str) -> str:
    """HHMM of a UTC timestamp expression, the integer `dim_time` is keyed on."""
    return f"CAST(strftime({ts}, '%H%M') AS INTEGER)"


def utc_timestamp_sql(text: str) -> str:
    """A timestamp string as a naive UTC TIMESTAMP, the form every warehouse
    time column holds.

    A stated offset (`Z`, `+02:00`) is honoured; a string that states none is
    taken as UTC. A plain cast to TIMESTAMP drops a stated offset and keeps
    the wall time, and a cast through TIMESTAMPTZ reads an offset-less string
    in the session's time zone, so the result would depend on the machine."""
    stated = f"CASE WHEN regexp_matches({text}, '(Z|[+-][0-9]{{2}}:?[0-9]{{2}})$') THEN {text} END"
    return f"COALESCE(make_timestamp(epoch_us(TRY_CAST({stated} AS TIMESTAMPTZ))), TRY_CAST({text} AS TIMESTAMP))"


def sanitize_remote_sql(remote: str) -> str:
    """A git remote with no user and no password, or NULL when what is left
    cannot be shown to be free of one: the SQL form of
    `parsers.claude_code.git_observe.sanitize_remote` (a test holds the two
    equal, and the patterns are its). Everything before the last `@` ahead of
    a `scheme://` URL's path goes: a token can sit there alone, and a
    password can hold an `@`. `git@host:path` is kept, since that form
    cannot carry a secret."""
    from ccutils.parsers.claude_code import git_observe as g

    def lit(pattern: re.Pattern) -> str:
        return "'" + pattern.pattern.replace("'", "''") + "'"

    trimmed = f"trim({remote})"
    kept = f"regexp_replace({trimmed}, {lit(g._SCHEME_URL)}, '\\1://\\2')"
    return (f"CASE WHEN regexp_matches({trimmed}, {lit(g._SCHEME_URL)}) "
            f"THEN CASE WHEN regexp_matches({kept}, {lit(g._CLEAN_SCHEME_URL)}) THEN {kept} END "
            f"WHEN NOT contains({trimmed}, '@') OR regexp_matches({trimmed}, {lit(g._KEPT_AS_WRITTEN)}) "
            f"THEN {trimmed} END")
