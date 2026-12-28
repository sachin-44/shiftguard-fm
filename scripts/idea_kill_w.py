import subprocess, io, sys, json
import numpy as np, pandas as pd
subprocess.run(["git","fetch","-q","origin","amendment34-results"],check=True)
ls=subprocess.run(["git","ls-tree","-r","--name-only","origin/amendment34-results"],capture_output=True,text=True,check=True).stdout.split()
res={}
for w in ["a35_m2ad_light","a35_m2ad_view"]:
    fs=[f for f in ls if f.startswith(w+"_") and "_design45_lag1_wdiag/" in f and f.endswith(".csv")]
    ds=[pd.read_csv(io.StringIO(subprocess.run(["git","show","origin/amendment34-results:"+f],capture_output=True,text=True).stdout)) for f in fs]
    d=pd.concat(ds); r=d[(d.policy=="rec_strat_k16")&d.w_true.notna()]
    s=r[r.w_true.abs()>0.01]
    acc={k:float((np.sign(s[k])==np.sign(s.w_true)).mean()) for k in ["w_unw","w_dsc","w_iw"] if s[k].notna().any()}
    si=s[s.w_iw.notna()]
    acc_iw_sub={k:float((np.sign(si[k])==np.sign(si.w_true)).mean()) for k in ["w_unw","w_dsc","w_iw"]}
    res[w]={"jobs":len(fs),"candidates":int(len(r)),"used":int(len(s)),"sign_acc":acc,"sign_acc_where_iw":acc_iw_sub,"n_iw":int(len(si)),
            "median_ess":float(r.w_ess.median()),"spearman":{k:float(s[[k,"w_true"]].corr("spearman").iloc[0,1]) for k in ["w_unw","w_dsc","w_iw"]}}
    res[w]["pass"]=bool(acc_iw_sub["w_iw"]>=acc_iw_sub["w_dsc"]+0.10 and res[w]["median_ess"]>=0.2)
print(json.dumps(res,indent=1))
