#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
g++ -std=c++17 -O3 -march=native -ffast-math -fno-math-errno -fopenmp main.cpp -o ternweave
