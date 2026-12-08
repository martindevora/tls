#!/bin/bash

set -e

run_tests=false
git_tag=""
for arg in "$@"; do
  if [[ "${arg}" == "--tests" ]]; then
    run_tests=true
  elif [[ -z "${git_tag}" ]]; then
    git_tag="${arg}"
  else
    echo "Unknown argument: ${arg}" >&2
    exit 1
  fi
done
if [[ -z "${git_tag}" ]]; then
  echo "Usage: $0 VERSION [--tests]" >&2
  exit 1
fi

CONDA_EXE="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "${CONDA_EXE}" ]]; then
  echo "Could not find conda. Set CONDA_EXE before running this script." >&2
  exit 1
fi
CONDA_BASE="$(${CONDA_EXE} info --base)"
export CONDA_EXE
export PATH="${CONDA_BASE}/condabin:${CONDA_BASE}/bin:${PATH}"

rm -f tests.log
rm -rf dist* .tox .pytest_cache build tls-reqs *egg-info
"${CONDA_EXE}" env remove -n tls-reqs -y 2>/dev/null || true
if [[ "${run_tests}" == true ]]; then
  if python -m tox -r > tests.log; then
    tests_results=$(grep "congratulations" tests.log || true)
    if [[ -z "${tests_results}" ]]; then
      echo "Tests failed; release aborted." >&2
      exit 1
    fi
  else
    echo "Tests failed; release aborted." >&2
    exit 1
  fi
else
  echo "Skipping tests (use --tests to run them)."
fi

if [[ "${run_tests}" == true && -f tools/verify_package.sh ]]; then
  # With the Python of the tests: the base one of conda may be newer than the pinned dependencies have binaries for
  # what the tests of the source tree cannot see: a file missing from the package, an import that only works from the checkout
  bash tools/verify_package.sh "$PWD/.tox/py311-gha/bin/python" || { echo "The built package does not install or run; release aborted." >&2; exit 1; }
fi

git pull
sed -i '1s/.*/TLS_VERSIONING = "'${git_tag}'"/' foldedleastsquares/version.py
git add foldedleastsquares/version.py
git commit -m "Preparing release ${git_tag}"
git tag "${git_tag}" -m "New release"
git push
git push --tags
set +e
rm -rf tls-reqs dist* .tox .pytest_cache build *egg-info
"${CONDA_EXE}" env remove -n tls-reqs -y 2>/dev/null || true
