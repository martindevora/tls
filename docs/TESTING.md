# Testing foldedleastsquares

How the tests are organised, when each kind runs in the life of a change and of a release, and what a new test has to declare.
The commands are in the "Build and test" section of `AGENTS.md`; this page is the reasoning.

## The two axes

Every test has a **type**, which says what it checks and decides *when* it runs, and it may have **conditions**, which say what it
needs and decide *where* it can run. They are independent.

| Type (marker) | What it checks | Offline | Example here |
|---|---|---|---|
| `unit` (the default) | One function with its inputs made by the test. | yes | `test_FAP.py`, `test_period_grid.py`, `test_duration_grid.py`, `test_cleaned_array.py`, `test_resample.py` |
| `integration` | A search (`transitleastsquares(t, y).power(...)`) on small synthetic or stored data, through the Python interface. | yes | `test_synthetic.py`, `test_multi_planet.py`, `test_stats_gap.py`, `test_uncertainties.py`, `test_shapes.py`, `test_pool.py` |
| `e2e` | A command launched from its entrypoint and run to the end. | yes | none yet (see "Open items") |
| `smoke` | That what the documents and the package promise exists: the names they import, the command and its options, the numbers they quote; that every `Pool` has an initializer. | yes | `test_docs.py`, `test_pools.py` |
| `regression` | A result that was validated once and must not change without a decision. | yes | none marked yet; the numbers asserted in `test_FAP.py` and `test_synthetic.py` are of this kind |
| `perf` | Time and scaling of what dominates a search. | yes | none yet (see "Open items") |

| Condition (marker) | Meaning |
|---|---|
| `network` | Needs an online service (Vizier). **Skipped, not failed, when the service cannot be reached or answers an error of the service**, with the reason in the report. `test_catalog_data.py`. |
| `slow` | More than about a minute. Keeps a test out of the fast gates, never out of the release. `test_shapes.py` (five searches: 199 s). |

A test with no type marker is a `unit` (`conftest.py` adds it). A test that runs a search has to say `integration`, so that the cost of
each stage can be read from the markers.

## The life of a change

| Stage | Runs | Where | Blocks |
|---|---|---|---|
| **While developing** | the tests of what you touch: `pytest foldedleastsquares/tests/test_pool.py -n 2` | your machine | nothing |
| **Pull request** | `py311-gha`: everything offline and not slow, with sockets disabled (`--disable-socket`), and the build and clean installation of the package (`tools/verify_package.sh`) | GitHub Actions (`.github/workflows/tests.yml`) | the merge |
| **Merge to master** | the same, on the merge result | GitHub Actions | the status of master |
| **Every night** | `py311-nightly`: the `network` and `slow` tests, with retries | GitHub Actions, scheduled (`nightly.yml`) | nothing, it reports |
| **Release** (`release.sh VERSION --tests`) | `tox -r`: `py311-gha` and `py311-local` together run every test, then `tools/verify_package.sh` | the machine of the release | the release |
| **After the release** | `tools/verify_release.sh VERSION`: the published version installed from PyPI in a clean container, and a search with it | any machine with Docker | the announcement |

Measured on 2026-12-06 with two hardware threads (the numbers describe that machine, read the proportions): the old gate (every test, `pytest -s -v
foldedleastsquares/tests/`) took 260 s and ran 14 tests, one skipped. `py311-gha` runs the 13 of them that are offline and not slow, and the new
`smoke` tests, in about a minute (53 s and 76 s in two runs of the same code on a shared machine); `py311-local` runs the two that are left (the slow one and the Vizier one). Together they run everything that the old
gate ran.

Two rules make the stages worth something:

1. **The gate reports everything that fails, it does not stop at the first.** There is no `-x` in tox: a gate with `-x` shows one broken test per attempt.
2. **A skip is not a pass.** `-ra` lists what was skipped and why. A release made with the Vizier test skipped because the service was down says so,
   and the owner decides.

## Tests that need the network, and GitHub Actions

Vizier is a shared service, and the machines of GitHub Actions are shared too. A pull request must not depend on it:

1. **The pull request gate cannot reach the network.** `py311-gha` deselects `network` and `slow` and runs with `--disable-socket --allow-unix-socket`
   (pytest-socket): a test with no `network` marker that touches a socket fails at once instead of hanging.
2. **Network tests run in the night and in the release, and only inform.**
3. **A service error is a skip, not a failure.** A `network` test that fails with an error of the network or of the service (connection refused, timeout,
   429, 5xx, `RemoteServiceError`) is reported as skipped with the error (`tests/service_errors.py`, applied in `conftest.py`). An assertion or any other
   error of the code still fails. If the service cannot be reached at all, the test is skipped before it starts.
4. **The night retries**: `--reruns 2 --reruns-delay 60`. The wait between requests is `FLS_TEST_NETWORK_DELAY` seconds (2; the night sets 5).

## What the tests may and may not do

- Be deterministic: seeded random numbers. **Never assert a number of seconds**: it is a statement about the machine that runs the test. Compare with an
  alternative measured in the same process at the same moment (a ratio), or check a property that does not depend on the clock. `test_pools.py` reads
  the code and fails for a `Pool` without an initializer.
- **Not depend on the number of cores of the machine.** `use_threads` defaults to `multiprocessing.cpu_count()`, which ignores the CPU affinity and the
  limits of a container; on a machine of 24 cores pinned to 2, the old suite started 24 processes per search and had not finished its fifth test after eight minutes (with the default at 2 it takes four). A test
  that wants parallelism asks for it (`use_threads=2`); `conftest.py` makes the default 2 for the rest.
- Ask of another package only what its documentation promises.
- Write nothing into the repository.

## Where things live

- `foldedleastsquares/tests/`: all the tests, one file per feature; `conftest.py` (root) defines the rules above, `pytest.ini` the markers,
  `tox.ini` the stages, `.github/workflows` the CI and the night.
- `tools/verify_package.sh`: builds the wheel, installs it in a clean environment away from the checkout, checks the data files, runs a search with it and
  the command line (CI job `package`, and a step of `release.sh --tests`). `tools/verify_release.sh VERSION`: the same from PyPI, in a clean container.

## Open items

- `test_validation.py` asserts nothing: both `try` blocks have a bare `except`, so it passes whatever `power(use_threads=0)` does. It should assert
  that the invalid `use_threads` raises. Its content was not changed when the markers were added.
- No `e2e` test of `python -m foldedleastsquares.command_line` on a stored light curve (the command runs a whole search); `verify_package.sh` only runs its `--help`.
- No `perf` test of the scaling of the pool (`period_chunk_size` and the initializer of 1.1.14 are tested for result and chunk size, not for the speed
  they give). A timing test has to compare with the serial run in the same process and skip when the machine is busy; the ratio still depends on how
  many physical cores the machine has, which is why it is not there yet.
- The tutorials (`tutorials/*.ipynb`) are not run by any stage.
