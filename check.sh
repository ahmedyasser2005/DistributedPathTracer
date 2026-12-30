#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
build=$(mktemp -d)
trap 'rm -f "$build/mpi_check"; rmdir "$build"' EXIT

mpicxx -std=c++23 -IDPT.Compute/src -IDPT.Core/include -IDPT.Distributed/include \
    DPT.Core/src/Logger.cpp DPT.Distributed/src/{Distributed,Process,Collectives}.cpp tests/mpi_check.cpp \
    -lstdc++exp -o "$build/mpi_check"

for ranks in 1 2 3 4; do
    timeout 20s mpirun --oversubscribe -np "$ranks" "$build/mpi_check" "$ranks"
    echo "PASS  $ranks MPI process(es), 16 tiles"
done

if [[ -n "${CHECK_ARCHIVE:-}" ]]; then
    tar -czf "$CHECK_ARCHIVE" -C "$build" mpi_check
fi
