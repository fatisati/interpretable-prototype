# Throwaway check: held-out PATIENTS. Does own expression predict "next to an activated fibrotic fibroblast" in patients not used for training?
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
B="/Users/mghandi/CDS/research/interpretable-prototype/"
a=ad.read_h5ad(B+"datasets/processed/vannan2025_xenium/vannan2025_xenium.h5ad")
X=sp.csr_matrix(a.X,dtype=np.float32); t=np.asarray(X.sum(1)).ravel(); t[t==0]=1
X=sp.csr_matrix(sp.diags(100/t)@X); X.data=np.log1p(X.data)
ct=a.obs.final_CT.astype(str).values; pat=a.obs.patient.astype(str).values
n=pd.read_csv(B+"runs/spatial_discovery/vannan2025_xenium/proximity_activated_fb.csv",dtype=str,keep_default_na=False).set_index("cell_id")["group"].reindex(a.obs_names.astype(str)).values
tm=np.asarray(X[ct=="Activated Fibrotic FBs"].mean(0)).ravel()
for c in ["Alveolar FBs","Interstitial Macrophages","Capillary","AT2","CD8+ T-cells","CD4+ T-cells","Venous","SMCs/Pericytes"]:
    m=np.where((ct==c)&np.isin(n,["near","far"]))[0]; y=(n[m]=="near"); g=pat[m]
    cm=np.asarray(X[ct==c].mean(0)).ravel(); keep=np.where(tm<cm)[0]
    for label,cols in (("all 343 genes",np.arange(X.shape[1])),(f"only {len(keep)} genes the fibroblast expresses less",keep)):
        aucs=[]
        for tr,te in GroupKFold(5).split(m,y,g):
            if y[te].sum()<30 or (~y[te]).sum()<30: continue
            Xtr=np.asarray(X[m[tr]][:,cols].todense()); mu=Xtr.mean(0); sd=Xtr.std(0)+1e-6
            mod=LogisticRegression(C=0.05,max_iter=300,class_weight="balanced").fit((Xtr-mu)/sd,y[tr])
            aucs.append(roc_auc_score(y[te],mod.predict_proba((np.asarray(X[m[te]][:,cols].todense())-mu)/sd)[:,1]))
        print(f"{c:26s} near {int(y.sum()):6d} far {int((~y).sum()):6d} | {label:48s} held-out-patient AUC {np.mean(aucs):.2f} ({min(aucs):.2f}-{max(aucs):.2f})",flush=True)
