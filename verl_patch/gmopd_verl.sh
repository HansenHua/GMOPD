#!/usr/bin/env bash
# Run from the project root. Forward all training flags to the same GMOPD trainer.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONPATH="$root:$root/verl${PYTHONPATH:+:$PYTHONPATH}"
exec torchrun --standalone --nproc-per-node="${GPUS:-1}" -m multi_opd.cli train \
  --teacher-backend verl "$@"
