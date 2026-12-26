#!/usr/bin/env bash
# Prints the key of the image build cache: one per set of requirement files, which
# the conda environment, the build's slow layers, is made from. The packages released
# beside this one are not part of it: the Dockerfile installs them after the environment.
# Every build platform reads and writes the registry cache ref `buildcache-<key>`, so an
# environment one platform has built is warm on the others, and trees whose requirements
# differ never evict each other's. Any other change reuses that ref up to the first layer
# it alters.
set -euo pipefail
cd "$(dirname "$0")"
cat requirements.yml requirements.txt requirements-dev.txt \
  | grep -vE '^(kvdbclient|cave-pipeline)\b' | sha256sum | cut -c1-16
