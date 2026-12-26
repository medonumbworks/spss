#!/bin/bash
# annealing at several exchange rates K (outcomes per EUR of net value): objective = any + K * sum(net); one core per run
SP=$1; SEC=$2; SEED=$3; shift 3
for K in "$@"; do $SP/opt $SEED $SEC 60000 800 30 2 results/pareto/p_$K.txt - - 0 0 $SP/T_w3x.f32 1000 $K $SP/excl.bin > results/pareto/p_$K.log 2>&1 & done; wait
for K in "$@"; do echo "$K $(tr -d '\n' < results/pareto/p_$K.txt.json)"; done
