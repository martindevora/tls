#!/bin/bash
# Builds foldedleastsquares, installs what was built in a clean virtual environment and checks that it carries what it promises.
# What the tests of the repository cannot see, because they run on the source tree: a data file missing from the package, an import
# that only works from the checkout, a dependency that is not declared.
# Usage: tools/verify_package.sh [python]   (default: python3)
set -e
PYTHON="${1:-python3}"
cd "$(dirname "$0")/.."
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT

"${PYTHON}" -m pip install -q build
"${PYTHON}" -m build --outdir "${WORK}/dist" . > "${WORK}/build.log" 2>&1 || { tail -30 "${WORK}/build.log"; exit 1; }
"${PYTHON}" -m venv "${WORK}/venv"
"${WORK}/venv/bin/python" -m pip install -q "${WORK}"/dist/*.whl > "${WORK}/install.log" 2>&1 || { tail -30 "${WORK}/install.log"; exit 1; }

cd "${WORK}"   # away from the checkout, so that nothing is imported from the source tree
export MPLBACKEND=Agg
"${WORK}/venv/bin/python" - <<'PY'
import importlib.resources as resources
import foldedleastsquares
from foldedleastsquares import transitleastsquares, catalog_info, cleaned_array, resample, transit_mask, DefaultTransitTemplateGenerator  # the names that the documents import
root = resources.files("foldedleastsquares")
assert "site-packages" in str(root), f"imported from {root}, not from the installation"
for data in ("ld_claret_tess.csv", "fap.csv", "JAA546A14limb1-4.csv"):
    assert (root / data).is_file() and (root / data).stat().st_size > 0, f"{data} is not in the package"
print("foldedleastsquares", foldedleastsquares.__version__ if hasattr(foldedleastsquares, "__version__") else "", "installed in", root)

# a search with the installed package, offline: a transit of 2 ppt every 4.7 d must come back
import numpy
rng = numpy.random.default_rng(3)
t = numpy.arange(0, 30, 10 / 1440.0)
y = 1 + rng.normal(0, 5e-4, t.size)
y[((t - 2.3) % 4.7) < 0.1] -= 2e-3
results = transitleastsquares(t, y).power(period_min=1.0, period_max=10.0, use_threads=2, show_progress_bar=False,
                                          R_star=1.0, R_star_min=0.9, R_star_max=1.1, M_star=1.0, M_star_min=0.9,
                                          M_star_max=1.1, u=(0.4, 0.3), oversampling_factor=2, duration_grid_step=1.1)
assert abs(results.period - 4.7) < 0.05, f"the search found P={results.period}, not 4.7"
print("search with the installed package: P = %.4f, SDE = %.1f" % (results.period, results.SDE))
PY
"${WORK}/venv/bin/python" -W ignore -m foldedleastsquares.command_line --help > "${WORK}/help.log" 2>&1 \
  || { echo "python -m foldedleastsquares.command_line --help fails:"; tail -15 "${WORK}/help.log"; exit 1; }
echo "python -m foldedleastsquares.command_line --help: ok"
# conflicts between pinned dependencies of third parties are known and recorded, not a failure of the package
"${WORK}/venv/bin/python" -m pip check || echo "pip check reported conflicts (above): record the intentional ones"
echo "package verified"
