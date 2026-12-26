#!/bin/bash
# band.sh SP SECONDS SEED T0 T1 K3...  : annealing with linear exchange rates (K1 = 2M outcomes per 1e-6 of P50, K3 outcomes per EUR), one core per rate, random starts
SP=$1; SEC=$2; SEED=$3; T0=$4; T1=$5; shift 5
for K in "$@"; do $SP/opt $SEED $SEC $T0 $T1 30 2 results/band/o_${K}_$SEED.txt - $SP/T_w1x.f32 1000 2000000 $SP/T_w3x.f32 1000 $K $SP/excl.bin > results/band/o_${K}_$SEED.log 2>&1 & done; wait
for K in "$@"; do echo "$K $(tr -d '\n' < results/band/o_${K}_$SEED.txt.json)"; done
