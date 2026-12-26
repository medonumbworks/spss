#!/bin/bash
# longer fast annealing around the knee; restartable (skips finished blocks)
SP=$1
for seed in 101 102 103 104 105 106; do for K in 7 9; do o=results/long/K${K}_s$seed; [ -s $o.log ] && grep -q "F " $o.log && continue; OMP_NUM_THREADS=3 python3 src/fast.py $SP 2 $K 6e8 3 $seed $o 0.137 0.12 0.002 > $o.log; done; done
