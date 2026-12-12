#!/bin/bash
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
if [[ ! -x "$root/ternweave" ]]; then
  bash "$root/build.sh"
fi
export OMP_NUM_THREADS="$3" OMP_DYNAMIC=FALSE
export OMP_WAIT_POLICY=PASSIVE
exec "$root/ternweave" "$1" "$2" "$3"
