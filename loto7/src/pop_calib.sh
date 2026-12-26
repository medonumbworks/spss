#!/bin/bash
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
job(){ [ -s results/popcv/calib_e$1_f$2.json ] || python3 src/pop_calib.py $1 $2 0.1 0.05; }
export -f job
for e in 0.02 0.1 0.2 0.3 0.4; do for f in 0 1 2; do echo $e $f; done; done | xargs -P 4 -L 1 bash -c 'job $0 $1'
