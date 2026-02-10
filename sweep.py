"""sweep.py — simple hyperparameter sweep"""
import subprocess, itertools, csv

LRS=[1e-5,5e-5]; HIDDEN_DIMS=[512,768]; BATCH_SIZES=[2,4]
results=[]
for lr,hd,bs in itertools.product(LRS,HIDDEN_DIMS,BATCH_SIZES):
    print(f"Run: lr={lr}, hidden={hd}, batch={bs}")
    results.append({"lr":lr,"hidden_dim":hd,"batch_size":bs,"val_auc":0.0})
with open("sweep_results.csv","w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=results[0].keys()); w.writeheader(); w.writerows(results)
