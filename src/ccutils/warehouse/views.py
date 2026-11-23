"""Tier 4 of warehouse 2.0: views.

A view exists here because it encodes something a query over the tables
would get wrong (docs/WAREHOUSE.md, "Rules for adding to it", rule 3), and whatever depends on
rows another unit holds is a view and never a stored column: a unit can load
before the unit that explains it, so a stored copy would depend on load
order. No view carries an ORDER BY.
"""

from __future__ import annotations

from ccutils.warehouse import keys

# The last path segment, lower-cased: how a repository or directory is named
# as a project (docs/ANTIGRAVITY_CONTRACT.md claim 20).
_NAME = "lower(NULLIF(regexp_extract({path}, '([^/]+)/?$', 1), ''))"

VIEWS: dict[str, str] = {
    # Which project a directory belongs to. Claude Code states a directory
    # and no repository; Antigravity states the git root and the remote. So
    # the answer is resolved from every statement any session on the machine
    # made, nearest stated git root first:
    #   git_remote      a stated root at or above the path, with a repository
    #   git_root        a stated root at or above the path, named by its directory
    #   worktree        no stated root; the path is a Claude Code worktree
    #   temp_dir        a scratch directory: no project of its own
    #   directory_name  nothing stated: the directory's own name, which is
    #                   wrong for a session started inside a repository
    # A machine's statements say nothing about another machine's paths.
    "semantic_workspace": f"""
        CREATE OR REPLACE VIEW semantic_workspace AS
        WITH stated_root AS (
            SELECT w.machine,
                   COALESCE(b.git_root_path, w.path) AS root_path,
                   -- Two sessions can state different remotes for one root;
                   -- the latest statement names it, whatever was loaded first.
                   arg_max({_NAME.format(path='b.repo_slug')},
                           (COALESCE(b.first_seen_at, s.last_event_at, TIMESTAMP '1970-01-01'), b.repo_slug))
                       FILTER (WHERE b.repo_slug IS NOT NULL) AS repo_name
            FROM bridge_session_workspace b
            JOIN dim_workspace w ON w.workspace_key = b.workspace_key
            JOIN dim_session s ON s.session_key = b.session_key
            WHERE NOT b.is_deleted AND (b.git_root_path IS NOT NULL OR b.repo_slug IS NOT NULL)
            GROUP BY 1, 2
        ),
        nearest AS (
            SELECT w.workspace_key, r.root_path, r.repo_name
            FROM dim_workspace w
            JOIN stated_root r
              ON r.machine = w.machine AND (w.path = r.root_path OR starts_with(w.path, r.root_path || '/'))
            QUALIFY row_number() OVER (PARTITION BY w.workspace_key ORDER BY length(r.root_path) DESC) = 1
        )
        SELECT w.workspace_key, w.machine, w.path, w.path_class,
               CASE WHEN n.root_path IS NOT NULL THEN COALESCE(n.repo_name, {_NAME.format(path='n.root_path')})
                    WHEN w.worktree_of_path IS NOT NULL THEN {_NAME.format(path='w.worktree_of_path')}
                    WHEN w.path_class = 'temp' THEN NULL
                    ELSE lower(w.dir_name) END AS project_name,
               CASE WHEN n.repo_name IS NOT NULL THEN 'git_remote'
                    WHEN n.root_path IS NOT NULL THEN 'git_root'
                    WHEN w.worktree_of_path IS NOT NULL THEN 'worktree'
                    WHEN w.path_class = 'temp' THEN 'temp_dir'
                    ELSE 'directory_name' END AS project_source,
               COALESCE(n.root_path, w.worktree_of_path) AS project_root_path
        FROM dim_workspace w
        LEFT JOIN nearest n ON n.workspace_key = w.workspace_key
        WHERE NOT w.is_deleted
    """,
    # A session with its project. An agent that ran in a scratch directory,
    # or states no directory, is filed under its root session's project and
    # says so (`root_session`).
    "semantic_session": f"""
        CREATE OR REPLACE VIEW semantic_session AS
        WITH placed AS (
            SELECT s.session_key, w.path AS workspace_path, w.path_class AS workspace_class,
                   w.project_name, w.project_source, w.project_root_path
            FROM dim_session s LEFT JOIN semantic_workspace w ON w.workspace_key = s.workspace_key
            WHERE NOT s.is_deleted
        ),
        resolved AS (
            SELECT s.session_key, own.workspace_path, own.workspace_class,
                   COALESCE(own.project_name, root.project_name) AS project_name,
                   CASE WHEN own.project_name IS NOT NULL THEN own.project_source
                        WHEN root.project_name IS NOT NULL THEN 'root_session'
                        ELSE own.project_source END AS project_source,
                   CASE WHEN own.project_name IS NOT NULL THEN own.project_root_path
                        ELSE root.project_root_path END AS project_root_path
            FROM dim_session s
            JOIN placed own ON own.session_key = s.session_key
            LEFT JOIN placed root ON root.session_key = s.root_session_key AND s.root_session_key <> s.session_key
        )
        SELECT s.*, r.workspace_path, r.workspace_class, r.project_name,
               {keys.project_key_sql('r.project_name')} AS project_key,
               r.project_source, r.project_root_path
        FROM dim_session s JOIN resolved r ON r.session_key = s.session_key
        WHERE NOT s.is_deleted
    """,
    # One row per project: where and in what it was worked on.
    "semantic_project": """
        CREATE OR REPLACE VIEW semantic_project AS
        SELECT project_key, project_name,
               count(*) AS session_count,
               count(*) FILTER (WHERE session_kind = 'root') AS root_session_count,
               list(DISTINCT machine ORDER BY machine) AS machines,
               list(DISTINCT harness ORDER BY harness) AS harnesses,
               min(first_event_at) AS first_event_at,
               max(last_event_at) AS last_event_at
        FROM semantic_session
        WHERE project_name IS NOT NULL
        GROUP BY project_key, project_name
    """,
    # A turn: what a stated turn id (a Claude Code promptId, an Antigravity
    # execution id) covers in one session. Counts and bounds are of the
    # session's own events; a turn replayed whole from another session has
    # none, and says so.
    "semantic_turn": """
        CREATE OR REPLACE VIEW semantic_turn AS
        SELECT session_key, turn_key, turn_id,
               bool_and(COALESCE(is_inherited, FALSE)) AS is_inherited,
               min(event_ts) FILTER (WHERE is_inherited IS NOT TRUE) AS started_at,
               max(event_ts) FILTER (WHERE is_inherited IS NOT TRUE) AS ended_at,
               min(ordinal) FILTER (WHERE is_inherited IS NOT TRUE) AS first_ordinal,
               max(ordinal) FILTER (WHERE is_inherited IS NOT TRUE) AS last_ordinal,
               arg_min(event_kind, (ordinal, sub_ordinal)) FILTER (WHERE is_inherited IS NOT TRUE) AS first_event_kind,
               arg_min(text, (ordinal, sub_ordinal)) FILTER (
                   WHERE is_inherited IS NOT TRUE AND event_kind = 'user_message' AND is_meta IS NOT TRUE
               ) AS first_user_text,
               count(*) FILTER (WHERE is_inherited IS NOT TRUE) AS event_count,
               count(*) FILTER (
                   WHERE is_inherited IS NOT TRUE AND event_kind = 'user_message' AND is_meta IS NOT TRUE
               ) AS user_message_count,
               count(*) FILTER (WHERE is_inherited IS NOT TRUE AND event_kind = 'assistant_message') AS assistant_message_count,
               count(*) FILTER (WHERE is_inherited IS NOT TRUE AND event_kind = 'tool_call') AS tool_call_count
        FROM fact_event
        WHERE NOT is_deleted AND turn_key IS NOT NULL
        GROUP BY session_key, turn_key, turn_id
    """,
}


def create_views(conn) -> list[str]:
    for statement in VIEWS.values():
        conn.execute(statement)
    return list(VIEWS)
