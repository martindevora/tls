#!/bin/bash
# Checks a published release the way a new user gets it: from PyPI, in a clean container. Run it after every release, before announcing it.
# Usage: tools/verify_release.sh VERSION   (needs Docker and internet; takes about 5 minutes)
set -e
VERSION="${1:?Usage: $0 VERSION}"
WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT
cat > "${WORK}/check.sh" <<INNER
set -e
export MPLBACKEND=Agg
pip install -q -U pip
pip install --no-cache-dir -q foldedleastsquares==${VERSION} 2>&1 | tail -3
python - <<'PY'
import importlib.metadata, numpy
from foldedleastsquares import transitleastsquares
assert importlib.metadata.version("foldedleastsquares") == "${VERSION}", importlib.metadata.version("foldedleastsquares")
rng = numpy.random.default_rng(3)
t = numpy.arange(0, 30, 10 / 1440.0)
y = 1 + rng.normal(0, 5e-4, t.size)
y[((t - 2.3) % 4.7) < 0.1] -= 2e-3
r = transitleastsquares(t, y).power(period_min=1.0, period_max=10.0, use_threads=2, show_progress_bar=False, R_star=1.0, R_star_min=0.9,
                                    R_star_max=1.1, M_star=1.0, M_star_min=0.9, M_star_max=1.1, u=(0.4, 0.3), oversampling_factor=2,
                                    duration_grid_step=1.1)
assert abs(r.period - 4.7) < 0.05, r.period
print("installed", importlib.metadata.version("foldedleastsquares"), "and found P =", round(float(r.period), 4))
PY
python -W ignore -m foldedleastsquares.command_line --help > /dev/null
python -m pip check || echo "pip check reported conflicts (above)"
INNER
docker run --rm -v "${WORK}:/check" python:3.11-slim bash /check/check.sh
echo "release ${VERSION} verified"
