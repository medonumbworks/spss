import json,sys
j=json.load(open(sys.argv[1])); n=open(sys.argv[2]+'.names').read().split("\n"); print(f"S {j['S']} J {j['J']} 6+1 pool {j['P61']} losing slips of others {j['NL']}; mean win prob of a crowd ticket {j['mean_win_prob_other']:.5f}")
print(f"{'set':8s} {'P(>=50k)':>10s} {'P50 6+1':>10s} {'P DS100k':>10s} {'P(any)':>8s} {'P(>=5)%':>8s} {'P(>=6)%':>8s} {'net tiers':>9s} {'net DS':>7s} {'net all':>8s} {'net/P(any)':>10s} {'losing slips':>12s}")
for s,k in zip(j['sets'],n): print(f"{k:8s} {s['P1_ge50k']:.4e} {s['p50_61']:.4e} {s['p_ds100k']:.4e} {s['p_any']:.5f} {100*s['p_ge5']:.5f} {100*s['p_ge6']:.6f} {s['net_tiers']:9.4f} {s['ds_net']:7.4f} {s['net_tiers']+s['ds_net']:8.4f} {s['net_tiers']/s['p_any']:10.4f} {s['mean_losing_slips']:12.4f}")
