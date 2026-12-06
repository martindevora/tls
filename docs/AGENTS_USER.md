# AGENTS.md for people who use foldedleastsquares (TLS)

Copy this file as the `AGENTS.md` of your project if you use an AI agent with `foldedleastsquares`, the Transit Least Squares search for
periodic transits. Every call below was run on 2026-12-06 with foldedleastsquares 1.1.14; if a version differs, check `--help` and the documents
(`docs/source/Python interface.rst`) before trusting it. The developer guide of the package is `AGENTS.md` at the root of the repository.

## What it is

- Install: `pip install foldedleastsquares` (**not** `transitleastsquares`: that is the original package of other authors and a different
  distribution). Import it as `from foldedleastsquares import transitleastsquares` (the class keeps the original name).
- Python 3.11 and the pinned versions of `setup.py` (numpy 2.1.1, numba 0.61.2, astropy 7.0.1, scipy 1.15.2). Installing it into an environment that
  has other versions of them will change them.

## A search, in the way that works

```python
import numpy
from foldedleastsquares import transitleastsquares, cleaned_array

t, y, dy = cleaned_array(t, y, dy)             # drops NaN and invalid values; dy is optional
model = transitleastsquares(t, y, dy)          # time in days, flux normalised to 1
results = model.power(
    period_min=1.0, period_max=10.0,
    use_threads=2,                             # ALWAYS give it, see below
    show_progress_bar=False,
    R_star=1.0, R_star_min=0.9, R_star_max=1.1,    # the star, solar units
    M_star=1.0, M_star_min=0.9, M_star_max=1.1,
    u=(0.4, 0.3),                              # quadratic limb darkening of the star
)
```

A synthetic light curve with a 2 ppt transit every 4.7 d (30 d at 10 min cadence, 5e-4 of noise) returned `period = 4.695`, `SDE = 14.8`,
`snr = 30.3`, `FAP = 8.0e-05`, `distinct_transit_count = 6` and `duration = 0.125` d.

## Reading the result

- `results.period`, `results.period_uncertainty`, `results.T0` (the epoch: the mid-time of a transit), `results.duration` (days), `results.transit_times`.
- `results.SDE` is the strength of the best peak of the periodogram (`results.periods`, `results.power`); `results.snr`; `results.FAP` is the false-alarm
  probability that `foldedleastsquares.FAP(SDE=...)` gives for that SDE.
- **`results.depth` is the mean flux inside the transit**, as a fraction of the normalised flux (`0.998` is a transit of 2 ppt), not the depth.
  `results.rp_rs` is the radius ratio.
- `transit_mask(t, period, 2 * duration, T0)` (from `foldedleastsquares`) gives the points to mask before searching for a second planet.
- A detection is a statement about a periodogram of the data you gave it. Do not report a period without looking at the folded light curve and the
  number of distinct transits (`results.distinct_transit_count`).

## What goes wrong

1. **Give `use_threads`.** The default is `multiprocessing.cpu_count()`, which ignores `taskset`, containers and cgroups: on a shared machine the
   search starts one process per core of the machine (it printed `Using all 24 CPU threads` on 2 allowed threads). Use the number of cores that you
   were given, and one BLAS thread (`OMP_NUM_THREADS=1`) is enough: the workers do no linear algebra.
2. **The command line is limited.** `python -m foldedleastsquares.command_line light_curve.csv [--output DIR]` runs a search with the default values and writes
   `<light_curve>_statistics.csv` and `<light_curve>_power.csv` (into `DIR`, which must exist, or next to the light curve). **`--config` does not work**
   (the search runs with the defaults): use the Python interface for anything else. The light curve is comma separated: time, flux, optional uncertainty.
3. **The stellar parameters matter.** The grid of periods and durations, and the limb darkening, come from `R_star`, `M_star` and `u`. `catalog_info(TIC_ID=...)`,
   `catalog_info(KIC_ID=...)` and `catalog_info(EPIC_ID=...)` read them from Vizier and need the network (the test of the package is skipped when Vizier answers nothing). Do not
   invent them: say that you used the defaults.
4. **The tutorials were written for the original package** and import `transitleastsquares`; do not copy their imports.
5. **Long light curves and wide period ranges are slow** (the cost grows with the number of periods and points). Search the range that you need.

## How to work with it

- Check an installed version with `python -c "import importlib.metadata as m; print(m.version('foldedleastsquares'))"`; the package has no
  `__version__` (`foldedleastsquares.version.TLS_VERSIONING` holds it).
- If you need many searches, run them one after the other with `use_threads` equal to the cores you were given, not several at once each with the
  default.
- When something fails, report the full error and the versions (`pip list | grep -i -E "foldedleast|numba|numpy|astropy"`), not a guess.
