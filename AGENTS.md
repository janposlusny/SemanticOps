# Working on SemanticOps

## One issue, one branch, one pull request

- Define a goal, acceptance test, statement budget and exclusions. Work on a `codex/` branch. Give parallel agents separate Git worktrees.
- Install hooks once per clone with `uv run prek install`. Run `scripts/check.sh` after each meaningful change and before every commit. Never use `--no-verify` or push to `main`.
- Commit and push reviewable steps. Open a draft PR, link the issue and review the diff. Include net lines and production statement change. Explain any growth. Merge only with green CI.
- Prefer deleting code when fixing a finding. Lower the ceiling in `scripts/size.py` as production shrinks toward 2,000 statements. Keep full-package coverage above the floor in `pyproject.toml`. Remove obsolete lint exceptions and avoid new ones.
- Reproduce bugs with a failing test first. Exercise behaviour through the single Hypothesis lifecycle machine and SQL invariants. Keep focused regressions. Use public boundaries for failures, never mock internal function names. Mark slow tests.

## Architecture and safety

- Follow the import layers in `pyproject.toml`. Use explicit persistence functions. Keep SQL in packaged `.sql` files. Avoid DI frameworks, ORMs and generic repositories.
- Keep source tables unchanged. Compute v1 length-prefixed UTF-8 SHA-256 revisions and apply contract deletion semantics in each transformation view.
- A change to source table, record ID, input fields or deletion semantics needs a new transformation ID. Use frozen manifest fields for materialisation, view generation and production convergence.
- Enforce server-side `ActorContext`, prohibit self-approval and isolate stakeholder acceptance results. Keep raw conversation text out of audit events, result failures and MLflow tags.
- Get explicit approval before adding workspace credentials, paid inference or deployment code. Document architecture changes as a dated entry in [DECISIONS.md](DECISIONS.md) before implementation.
- Update [STATUS.md](STATUS.md) when evidence changes. Report local verification, simulations, workspace evidence and untested assumptions separately. Local DuckDB and SQLite checks cannot establish Delta or Lakebase behaviour.
