#!/bin/sh
# Run at the repository root after installing the package.
set -eu
export OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg
python3 -m unittest discover -s tests
for example in examples/0*.py; do
    python3 -m "examples.$(basename "$example" .py)"
done
python3 -m examples.stokes
python3 -m reproduction.check
python3 -m reproduction.plates
python3 -m reproduction.curved_velocity
