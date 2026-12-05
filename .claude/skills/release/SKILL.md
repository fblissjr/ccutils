---
name: release
description: Bump version in pyproject.toml + PARSER_VERSION, promote CHANGELOG's Unreleased section, create git tag. Use when cutting a release.
disable-model-invocation: true
---

## Release workflow

### Step 1: Determine version

Ask the user what version to release, or infer from CHANGELOG.md's
`[Unreleased]` content (semver bump matching the size of what's listed).
Semver only, no major bump without explicit permission.

### Step 2: Preflight checks

Run all checks before making changes:

1. **Working tree clean**: `git status` must show no uncommitted changes
2. **Tests pass**: `uv run pytest tests/ --confcutdir=tests -x -q`
3. **CHANGELOG has content to promote**: Verify `CHANGELOG.md`'s `[Unreleased]` section is non-empty
4. **No tag collision**: `git tag -l "v{version}"` must return empty

If any check fails, report and stop.

### Step 3: Bump version -- three places, together

Per `CLAUDE.md`, "Versioning", these move together: `PARSER_VERSION`
stamps lake rows and every warehouse row, so rows from different code would
otherwise be indistinguishable:

1. `pyproject.toml` -- `version = "{new_version}"`
2. `src/ccutils/_version.py` -- `PARSER_VERSION = "{new_version}"` (stamps
   lake rows and every warehouse row; bump it with the pyproject version
   every time)
3. `CHANGELOG.md` -- promote `[Unreleased]` to `## {new_version}` (rename
   the heading; leave a fresh empty `[Unreleased]` above it for subsequent work)

### Step 4: Check the prose against the code

A release is when a stale sentence gets published. Before tagging:

1. `uv run pytest tests/test_warehouse_recipes.py --confcutdir=tests` --
   every SQL recipe in `docs/WAREHOUSE.md` and `README.md` still binds
   against the schema.
2. For each name the promoted CHANGELOG section says was removed or renamed,
   grep `README.md`, `docs/`, `.claude/skills/` and the CLI help for it.
3. If the `claim-audit` skill is installed, run it over `README.md` and the
   promoted CHANGELOG section. It re-derives each claim by running a
   command instead of reading and agreeing.

Fix what they find before proceeding.

### Step 5: Commit and tag

```bash
git add pyproject.toml src/ccutils/_version.py CHANGELOG.md
git commit -m "release: {version}"
git tag "v{version}" -m "v{version}: {one-line summary from CHANGELOG}"
```

### Step 6: Report

Show:
- Version bumped to
- Tag created
- Reminder: `git push && git push --tags` when ready to publish
