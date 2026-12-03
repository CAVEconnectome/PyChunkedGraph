#!/usr/bin/env bash
# Prints the key of the image build cache: one per set of requirement files, which
# the conda environment, the build's slow layers, is made from. Every build platform
# reads and writes the registry cache ref `buildcache-<key>`, so an environment one
# platform has built is warm on the others, and trees whose requirements differ never
# evict each other's. Any other change reuses that ref up to the first layer it alters.
set -euo pipefail
cd "$(dirname "$0")"
cat requirements.yml requirements.txt requirements-dev.txt | sha256sum | cut -c1-16
