# Throwaway check: can a cell's OWN expression predict "next to X vs far from X" in a held-out section / mouse?
import anndata as ad, numpy as np, pandas as pd, scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
B="/Users/mghandi/CDS/research/interpretable-prototype/"
def prep(a):
    X=sp.csr_matrix(a.X,dtype=np.float32); t=np.asarray(X.sum(1)).ravel(); t[t==0]=1
    X=sp.csr_matrix(sp.diags(100/t)@X); X.data=np.log1p(X.data); return X
def cv(X,y,g,ct_mask,drop=None,name=""):
    out=[]
    cols=np.ones(X.shape[1],bool)
    if drop is not None: cols[drop]=False
    for h in np.unique(g[ct_mask]):
        tr=ct_mask&(g!=h); te=ct_mask&(g==h)
        if y[te].sum()<20 or (~y[te]).sum()<20 or y[tr].sum()<50: continue
        Xtr=X[tr][:,cols]; mu=np.asarray(Xtr.mean(0)).ravel(); sd=np.sqrt(np.asarray(Xtr.multiply(Xtr).mean(0)).ravel()-mu**2)+1e-6
        f=lambda M: (np.asarray(M.todense())-mu)/sd
        m=LogisticRegression(C=0.05,max_iter=300,class_weight="balanced").fit(f(Xtr),y[tr])
        out.append(roc_auc_score(y[te],m.predict_proba(f(X[te][:,cols]))[:,1]))
    print(f"{name:55s} held-out AUC mean {np.mean(out):.2f} range {min(out):.2f}-{max(out):.2f} folds {len(out)}",flush=True)
# NSCLC contact niches
a=ad.read_h5ad(B+"datasets/raw/pentimalli2025_nsclc3d/preprocessed_objects/preprocessed_objects/cosmx.h5ad")
X=prep(a); ct=a.obs.celltypes.astype(str).values; sec=a.obs.section.astype(str).values
means={c:np.asarray(X[ct==c].mean(0)).ravel() for c in np.unique(ct)}
for tag,tgt in [("tumor","Tumor cells"),("tcell","Cytotoxic T cells"),("fibroblast","Fibroblasts")]:
    n=pd.read_csv(B+f"runs/spatial_discovery/pentimalli2025_nsclc3d/proximity_{tag}.csv",dtype=str,keep_default_na=False).set_index("cell_id")["group"].reindex(a.obs_names.astype(str)).values
    for c in ["Macrophages","Fibroblasts","Tumor cells","Cytotoxic T cells"]:
        if c==tgt: continue
        m=(ct==c)&np.isin(n,["near","far"]); y=(n=="near")
        if m.sum()<2000: continue
        cv(X,y,sec,m,None,f"NSCLC {c} next to {tgt}: all genes")
        drop=np.where(means[tgt]>=means[c])[0]
        cv(X,y,sec,m,drop,f"NSCLC {c} next to {tgt}: without {len(drop)} genes higher in neighbour")
# Zeng plaques
z=ad.read_h5ad(B+"datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad"); z=z[z.obs.group.astype(str)=="disease"].copy()
X=prep(z); ct=z.obs.top_level_cell_type.astype(str).values; mo=z.obs.label.astype(str).values; ring=z.obs.plaque_ring.astype(str).values
cv(X,np.isin(ring,["10-20","20-30"]),mo,(ct=="Astro")&np.isin(ring,["10-20","20-30",">50"]),None,"Zeng astrocytes 10-30 um vs >50, leave one mouse out")
cv(X,ring=="0-10",mo,(ct=="Micro")&np.isin(ring,["0-10",">50"]),None,"Zeng microglia 0-10 um vs >50, leave one mouse out")
