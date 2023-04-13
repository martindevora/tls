#!/bin/bash

rm tests.log
rm dist* -r
rm -r .tox
rm -r .pytest_cache
rm -r build
rm -R tls-reqs
rm -R *egg-info
set -e
tox -r > tests.log
tests_results=$(cat tests.log | grep "congratulations")
if ! [[ -z ${tests_results} ]]; then
  echo "Building"
  set +e
  rm dist* -r
  rm -r .tox
  rm -r .pytest_cache
  rm -r build
  rm -R tls-reqs
  set -e
  git_tag=$1
  git pull
  sed -i '1s/.*/TLS_VERSIONING = "'${git_tag}'"/' foldedleastsquares/version.py
  git add foldedleastsquares/version.py
  git commit -m "Preparing release ${git_tag}"
  git tag ${git_tag} -m "New release"
  git push && git push --tags
else
  echo "Failed tests"
fi
set +e
rm -R lcbuilder-reqs
rm dist* -r
rm -r .tox
rm -r .pytest_cache
rm -r build
rm -R *egg-info
set -e
