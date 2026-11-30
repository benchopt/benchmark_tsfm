"""Print the pip requirements declared by the benchmark's components.

The ``requirements`` class attribute of the objective, datasets, solvers and
plots is the single source of truth for this benchmark's dependencies:
``benchopt install`` reads it, and this script exposes it to everything run
outside of benchopt (CI, helper scripts), so no other file repeats it::

    python scripts/list_requirements.py objective.py solvers/chronos2.py \
        > requirements.txt
    pip install --group dev -r requirements.txt

Without arguments, the requirements of all components are listed. Only the
standard library is used, and files are parsed, not imported, so this runs
before any dependency is installed.
"""

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = ["objective.py", "datasets/*.py", "solvers/*.py", "plots/*.py"]
PIP_PREFIX = "pip::"


def read_requirements(path):
    """Return the ``requirements`` of every class defined in ``path``."""
    tree = ast.parse(Path(path).read_text(), filename=str(path))
    requirements = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for stmt in node.body:
            if isinstance(stmt, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "requirements" for t in stmt.targets
            ):
                requirements.extend(ast.literal_eval(stmt.value))
    return requirements


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "files",
        nargs="*",
        type=Path,
        help="Component files to read (default: all components).",
    )
    files = parser.parse_args(argv).files or sorted(
        p for pattern in COMPONENTS for p in ROOT.glob(pattern)
    )

    requirements = set()
    for path in files:
        for req in read_requirements(path):
            if not req.startswith(PIP_PREFIX):
                sys.exit(f"{path}: {req!r} is not a {PIP_PREFIX} requirement")
            requirements.add(req.removeprefix(PIP_PREFIX))
    print("\n".join(sorted(requirements)))


if __name__ == "__main__":
    main()
