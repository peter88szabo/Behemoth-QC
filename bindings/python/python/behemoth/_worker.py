"""Private, one-shot worker. Invoked by file path in an isolated interpreter."""

import sys
from pathlib import Path


if __name__ == "__main__":
    # -I excludes the job directory and PYTHONPATH. Import the exact package
    # that started this worker, even for a user-local wheel or a path with spaces.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from behemoth._native import _execute

    try:
        _execute(sys.argv[2:], Path(sys.argv[1]))
    except (RuntimeError, OSError) as exc:
        print(f"behemoth: {exc}", file=sys.stderr)
        sys.exit(1)
