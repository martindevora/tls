# AGENTS.md — foldedleastsquares (TLS, the Transit Least Squares search)

## Git workflow

- Remote `origin`: `martindevora/tls` (private). The default branch is **`master`**. The original project is `hippke/tls`
  (Hippke and Heller 2019); this fork is published on PyPI as `foldedleastsquares`, the class is still `transitleastsquares`.
- Work on a branch and open a pull request. Do not push to `master` and do not tag: `release.sh` does both.
- **Every pull request updates the documentation that it touches, everywhere, in the same pull request:** see "Documentation goes
  in the same pull request" at the end of this file.

## Read the `docs/` folder first

| When you... | Read |
|---|---|
| write, change, run or fix a test, touch the CI or `release.sh` | `docs/TESTING.md`: the types of test, the stages (pull request, merge, night, release, after the release), what a test may do |
| change the Python interface (parameters, results, defaults) | `docs/source/Python interface.rst`; `test_docs.py` fails when a document imports a name that does not exist |
| change the command line | `docs/source/Command.rst` |
| change the installation or the supported versions | `README.md`, `docs/source/Installation.rst` |
| explain the package to a person who uses it | `docs/AGENTS_USER.md`, the guide that users copy as their `AGENTS.md` |

## Before making changes

Understand the request fully before writing code; ask when it is ambiguous. This package is the first link of a chain with exact
pins (`foldedleastsquares` → `lcbuilder` → `exoml` → `dearwatson` → `sherlockpipe`): a change here is released and then bumped at
every step, so it is not made lightly.

## Architecture

```
foldedleastsquares/
├── main.py                  # transitleastsquares: the class and power(), the search and the pool of processes
├── core.py                  # numba kernels of the search of one period (search_period, running_mean, ...)
├── grid.py                  # transit duration T14 and the helpers of the grids
├── template_generator/      # the transit templates (default, tailed, custom) and their period and duration grids
├── stats.py                 # SDE, SNR, odd/even, pink noise, the statistics after the search
├── results.py               # transitleastsquaresresults
├── helpers.py               # cleaned_array, resample, transit_mask, ...
├── catalog.py               # limb darkening, mass and radius of KIC / EPIC / TIC stars from Vizier (needs the network)
├── validate.py              # validation of the parameters of power()
├── command_line.py          # python -m foldedleastsquares.command_line (a script: it parses the arguments on import)
├── tls_constants.py, version.py
└── tests/
```

### Execution flow of `power()`

1. `validate.py` checks the parameters; `use_threads` defaults to `multiprocessing.cpu_count()`.
2. The template generator builds the period grid (Ofir 2014) and the duration grid; the limb-darkened templates are cached.
3. **One period = one task.** With `use_threads > 1` a `multiprocessing.Pool` runs `search_period` over the periods. Since 1.1.14 the
   light curve and the template cache are given to every worker **once** (`initializer=_init_worker`), not pickled with every
   period (it was ~1 MB per period, more than 20 GB for a long grid), and the periods go in chunks (`period_chunk_size`: at most 16,
   at least 16 chunks per worker).
4. The statistics (SDE, SNR, FAP, odd/even, transit times) are computed from the best period; the results object is returned.

## Environment

- Python 3.11. The dependencies are pinned in `setup.py` (`numpy==2.1.1`, `numba==0.61.2`, `astropy==7.0.1`, ...); `tox` builds the
  environment. A development venv: `pip install -e .` plus `pytest pytest-xdist pytest-timeout pytest-socket pytest-rerunfailures`.
- The kernels are numba with `parallel=False` and the package does no linear algebra (no `linalg`, `dot`, `lstsq`, `polyfit`):
  the parallelism is the processes of the pool and nothing else (see "Pools and threads").

## Build and test

- `tox -e py311-gha`: the pull request gate (offline, not slow). `tox -e py311-local`: the network and slow tests. `tox -r` runs both,
  and it is what `release.sh --tests` runs. Details and the reasoning: `docs/TESTING.md`.
- `bash tools/verify_package.sh python`: builds the wheel, installs it in a clean environment away from the checkout, runs a search
  with it and the command line. `bash tools/verify_release.sh VERSION`: the same from PyPI in a Docker container, after a release.
- Do not assert seconds in a test. Compare with an alternative measured in the same process, or check a property that does not
  depend on the clock.

## Pools and threads

- The default `use_threads` is `multiprocessing.cpu_count()`, which **ignores the CPU affinity and the limits of a container or a
  cgroup**: on a machine with 24 cores pinned to 2 (`taskset`) a search that is given no number starts 24 processes. Pass
  `use_threads`. The tests do not depend on it: `conftest.py` makes the default 2 (or the affinity if it is smaller).
- BLAS threads: the workers of the pool run numba kernels and numpy element-wise operations and no linear algebra, so there is no
  `one_blas_thread_per_worker` initializer here, unlike in SHERLOCK and dearwatson where the workers do run it. `test_pool.py` checks
  that every `Pool` of the package has an `initializer`; if you add linear algebra to a worker, limit the BLAS threads there.
- Checked on 2026-12-06 with the CPU time of one search (60 d at 5 min cadence, 3890 periods, `use_threads=2`, two repetitions each):
  26.8 s and 26.8 s of CPU (user + sys) with the BLAS threads free, 26.5 s and 25.6 s with `OMP_NUM_THREADS=OPENBLAS_NUM_THREADS=1`.
  The same work: the workers do not use BLAS. The wall time differed (25.9 and 26.5 s against 23.5 and 18.8 s) because the machine was
  shared and the two hardware threads were SMT siblings, which says nothing about BLAS: compare CPU time, not wall time, for this.

## Release

`release.sh VERSION --tests`: runs `tox -r` (the gates `gha` and `local`), builds the check of the package, bumps
`foldedleastsquares/version.py`, tags and pushes. It runs `git push --tags`, which uploads **every local tag**: compare `git tag` with
`git ls-remote --tags origin` first, or release from a clean clone. GitHub does not start the upload workflow when more than three
tags arrive in one push. `python-publish.yml` uploads on a tag with Python 3.11 and does **not** run the tests: the tests are the
gate of `release.sh`. After the release, `tools/verify_release.sh VERSION`.

## Known issues

- The tutorials (`tutorials/*.ipynb`) were written for the original package and import `transitleastsquares`; they have not been
  re-run or updated for this fork.
- `README.md` and the Read the Docs pages still carry the links, badges and attribution of the original project (`hippke/tls`,
  Travis); only the installation, import and command line instructions were corrected.
- `python-publish.yml` publishes on a tag without running the tests.
- `command_line.py` parses the arguments when it is imported, so it cannot be imported as a library module.
- **`--config` of the command line does not work** (found on 2026-12-06 by running the documented examples): `int(config["File"]["delimiter"])` raises for `,`, the broad `except` falls back to the defaults, and a valid delimiter would then hit `args.delimiter`, which the parser never defines. `--output` is a directory (`os.path.join(args.output, <lightcurve> + "_statistics.csv")`), not a file name. Not fixed: production code was out of the scope of the pull request that found it.

- **The weights of `final_T0_fit` are not the uncertainties** (found on 2026-12-08, inherited from `hippke/tls`): a point is weighted by
  the inverse square of the flux `int(duration / 2) + 1` positions before it, so in practice the fit is unweighted and ignores
  `dy`. Kept as it is (`core._best_t0_trial`) so that results do not change; fixing it needs its own validation.

## Documentation goes in the same pull request

**Every pull request updates the documentation that its change touches, everywhere it is written, in that same pull request**:
`README.md`, `docs/source/*.rst` (the Python interface, the command line, the installation, the FAQ and the changelog under
*Unreleased*), `docs/TESTING.md`, `docs/AGENTS_USER.md`, this file, the docstrings and the tutorials. Performance changes included: a
default, a limit, a log line or a number that changed. Search the documents for the old behaviour before you open the pull request
(`grep -rn`), run `test_docs.py`, and put a `Docs` section in the description with what you updated or why nothing needed to be (the
template of the pull request has it). When the change is consumed by lcbuilder, dearwatson or SHERLOCK, the pull request that bumps
the pin there updates their documents. Numbers in documents say where they come from (target, machine, repetitions) and are ratios,
not promises in seconds.
