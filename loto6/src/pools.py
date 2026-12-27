#!/usr/bin/env python3
"""Reconstruct the pools of Loto 6/45 from winners x payouts and test the split of the fund."""
import pandas as pd, numpy as np
d=pd.read_csv('data/winners.csv').sort_values('date').reset_index(drop=True)
for k in ("6","5+1","5","4","3"): d['P'+k]=d['w'+k]*d['p'+k]
d['r43']=d.P4/d.P3; d['r53']=d.P5/d.P3
pd.set_option('display.width',250); pd.set_option('display.max_columns',40); pd.set_option('display.max_rows',500)
print(d[['date','round','w6','p6','w5+1','p5+1','w5','p5','w4','p4','w3','p3','P5','P4','P3','r43','r53','total_payout']].tail(60).to_string(index=False))
print(d[['r43','r53']].describe().T)
