#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
cd scripts
python3 -c 'from cover import SEED; print("seed", SEED)'
python3 -m pytest -q -p no:cacheprovider test_cover.py
