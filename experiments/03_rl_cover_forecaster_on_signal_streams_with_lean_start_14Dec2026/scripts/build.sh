#!/bin/sh
set -eu
cd "$(dirname "$0")/../lean"
cmp lean-toolchain ../../../lean/lean-toolchain
echo "Deterministic proof, no random draws. Replay seed 20261214."
cat lean-toolchain
lean --version
echo "lake build"
lake build
echo "lake env lean Signal.lean"
lake env lean Signal.lean
