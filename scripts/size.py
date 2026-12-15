"""Count Python statements independently of formatting and coverage exclusions."""

import ast
from pathlib import Path

LIMIT = 2606  # Lower with each reduction toward 2,000.
count = sum(
    isinstance(node, ast.stmt)
    for path in Path("src").rglob("*.py")
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path)))
)
print(f"Production Python statements: {count:,} / {LIMIT:,}")
if count > LIMIT:
    raise SystemExit(f"Over budget by {count - LIMIT} statements")
