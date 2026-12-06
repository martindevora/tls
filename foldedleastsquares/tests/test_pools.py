"""Every Pool of the package starts its workers with an initializer.

The light curve and the template cache are the same for every period, so a worker receives them once when it starts and not with every
task (1.1.14: it was ~1 MB per period). A Pool added without an initializer would go back to sending data with every task, and a worker that
does linear algebra would need to limit the threads of BLAS there. The check reads the code, so it does not depend on the machine.
"""
import ast
import pathlib

import pytest

pytestmark = pytest.mark.smoke

PACKAGE = pathlib.Path(__file__).resolve().parents[1]


def test_every_pool_of_the_package_has_an_initializer():
    missing = []
    pools = 0
    for path in PACKAGE.rglob("*.py"):
        if "tests" in path.parts:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", None)) == "Pool":
                pools += 1
                if not any(keyword.arg == "initializer" for keyword in node.keywords):
                    missing.append(f"{path.relative_to(PACKAGE)}:{node.lineno}")
    assert pools, "the check does not find the Pool of the search: it has to be updated"
    assert not missing, f"Pool without an initializer: {missing}"
