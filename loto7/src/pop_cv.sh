#!/bin/bash
# restartable cross-validation batch: skips jobs whose output already exists
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
O=results/popcv; mkdir -p $O
job(){ g=$1; f=$2; tb=$3; o=results/popcv/$(echo $g|tr ',' '-')_f${f}_tb$tb.json; [ -s $o ] || (python3 src/popfeat.py $g $f 0.2 $tb > $o.tmp 2> $o.err && mv $o.tmp $o && rm -f $o.err); }
export -f job
for g in none gap pair gap,pair gap,quad gap,row7,col7 gap,row5,col5 gap,row10,col10 gap,row6,col6 gap,row8,col8 gap,pair,quad,run; do for f in 0 1 2; do echo $g $f 0.1; done; done | xargs -P 3 -L 1 bash -c 'job $0 $1 $2'
echo finished
