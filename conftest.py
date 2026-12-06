"""Test configuration shared by foldedleastsquares/tests.

Tiers (select them with -m, the stages of tox.ini do):

* ``pytest``                             everything.
* ``pytest -m "not network and not slow"`` the fast offline tier, what the CI runs on every pull request.
* ``pytest -m network``                  the online checks (Vizier).
* ``pytest -m unit``                     only the unit tests; a test with no type marker is a unit test.

A test that needs an online service carries ``pytestmark = pytest.mark.network`` (or the decorator). It is skipped, not
failed, when the service cannot be reached or answers an error of the service, so that an outage of Vizier does not block a
release. The wait between requests, to be kind with the service, is ``FLS_TEST_NETWORK_DELAY`` seconds (2 by default).
"""
import multiprocessing
import os
import socket
import time

import pytest

from foldedleastsquares.tests.service_errors import is_service_error

NETWORK_HOSTS = (("vizier.cds.unistra.fr", 443),)
TYPES = ("integration", "e2e", "smoke", "regression", "perf")
_reachability = {}


def _reachable(host, port):
    key = (host, port)
    if key not in _reachability:
        try:
            with socket.create_connection(key, timeout=5):
                _reachability[key] = True
        except OSError:
            _reachability[key] = False
    return _reachability[key]


def pytest_collection_modifyitems(config, items):
    for item in items:
        if not any(item.get_closest_marker(kind) for kind in TYPES):
            item.add_marker(pytest.mark.unit)


@pytest.fixture(autouse=True)
def _the_default_number_of_processes_does_not_depend_on_the_machine(monkeypatch):
    """``use_threads`` defaults to ``multiprocessing.cpu_count()``, which ignores the CPU affinity and the limits of a container: a
    search that is given no number of processes starts as many as the machine has cores (24 on a development machine pinned to
    2 hardware threads). A test that wants parallelism asks for it; the rest do not depend on the machine."""
    monkeypatch.setattr(multiprocessing, "cpu_count", lambda: min(len(os.sched_getaffinity(0)), 2))


@pytest.fixture(autouse=True)
def _network_tests_are_polite_and_skip_when_offline(request):
    if request.node.get_closest_marker("network") is None:
        yield
        return
    unreachable = [host for host, port in NETWORK_HOSTS if not _reachable(host, port)]
    if unreachable:
        pytest.skip("online service not reachable: " + ", ".join(unreachable))
    delay = float(os.environ.get("FLS_TEST_NETWORK_DELAY", "2"))
    if delay > 0:
        time.sleep(delay)
    yield


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    """A test marked network that fails with an error of the network or of the service is a skip, not a failure."""
    outcome = yield
    report = outcome.get_result()
    if call.when == "call" and report.failed and call.excinfo is not None \
            and item.get_closest_marker("network") is not None and is_service_error(call.excinfo.value):
        report.outcome = "skipped"
        report.longrepr = (str(item.fspath), item.location[1] or 0,
                           f"Skipped: online service error ({type(call.excinfo.value).__name__}): {call.excinfo.value}")
