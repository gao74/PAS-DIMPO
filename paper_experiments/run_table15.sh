#!/usr/bin/env bash
set -e
cd "$(dirname "$0")/.."
python scripts/run_experiment_matrix.py --only-table "Table 15"
