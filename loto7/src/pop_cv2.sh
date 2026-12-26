#!/bin/bash
# hyper-parameters of the chosen feature set (restartable)
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
job(){ g=$1; f=$2; t=$3; tb=$4; o=results/popcv/${g}_f${f}_t${t}_tb$tb.json; [ -s $o ] || (python3 src/popfeat.py $g $f $t $tb > $o.tmp 2> $o.err && mv $o.tmp $o && rm -f $o.err); }
export -f job
for c in "0.1 0.1" "0.4 0.1" "0.2 0.05" "0.2 0.2"; do for f in 0 1 2; do echo pair $f $c; done; done | xargs -P 3 -L 1 bash -c 'job $0 $1 $2 $3'
echo finished
