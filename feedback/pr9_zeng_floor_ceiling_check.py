import sys, numpy as np, pandas as pd, scipy.sparse as sp, anndata as ad
from pathlib import Path
CV="/Users/mghandi/CDS/research/interpretable-prototype-clean-v2"
sys.path.insert(0, CV+"/spatial"); sys.path.insert(0, CV)
import zeng_metacell_score as zs
a=ad.read_h5ad("/Users/mghandi/CDS/research/interpretable-prototype/datasets/processed/zeng2023_starmap_ad/zeng2023_starmap_ad.h5ad")
a=a[a.obs["group"].astype(str)=="disease"].copy()
genes_path=CV+"/results/spatial_metacells/zeng2023_starmap_ad/deseq2/genes.csv"
deseq=pd.read_csv(genes_path)
o=a.obs; rng=np.random.default_rng(0)
mouse=o["label"].astype(str).values; ct=o["top_level_cell_type"].astype(str).values; ring=o["plaque_ring"].astype(str).values
X=sp.csr_matrix(a.X).astype(float); lib=np.asarray(X.sum(1)).ravel()
L=X.multiply(1/np.maximum(lib,1)[:,None]).tocsr()*100; L.data=np.log1p(L.data)
gi={g:i for i,g in enumerate(a.var_names)}
score=np.zeros(a.n_obs)
for grp,t in [("Micro 0-10","Micro"),("Astro 10-30","Astro")]:
    h=deseq[(deseq.group==grp)&deseq.hit]
    up=[gi[g] for g in h[h.log2fc>0].gene]; dn=[gi[g] for g in h[h.log2fc<0].gene]
    s=np.asarray(L[:,up].mean(1)).ravel()-(np.asarray(L[:,dn].mean(1)).ravel() if dn else 0)
    score[ct==t]=s[ct==t]
def chunks(keys, order_val, size=75):
    out=np.empty(a.n_obs,object)
    for k in pd.unique(keys):
        i=np.where(keys==k)[0]; i=i[np.argsort(order_val[i],kind="stable")]
        n=max(1,round(len(i)/size))
        for j,part in enumerate(np.array_split(i,n)): out[part]=f"{k}|{j}"
    return out
r=rng.random(a.n_obs)
near_lab=np.where(np.isin(ring,["0-10"]),"a",np.where(np.isin(ring,["10-20","20-30"]),"b",np.where(ring==">50","z","m")))
sets={
 "random, mixed cell types (floor)": chunks(mouse, r),
 "random within cell type (floor, pure)": chunks(np.char.add(np.char.add(mouse,"|"),ct), r),
 "oracle: sorted by niche-gene score, expression only": chunks(np.char.add(np.char.add(mouse,"|"),ct), score + 1e-9*r),
 "oracle: grouped by ring label (ceiling)": chunks(np.char.add(np.char.add(np.char.add(mouse,"|"),ct),np.char.add("|",near_lab)), r),
}
# variant of the fold change with the whole-cell library as denominator
def lfc_lib(M, near, libv):
    sn=np.asarray(M[near].sum(0)).ravel(); sf=np.asarray(M[~near].sum(0)).ravel()
    return np.log2((sn+0.5)/(libv[near].sum()+1)*1e6)-np.log2((sf+0.5)/(libv[~near].sum()+1)*1e6)
def kept_lib(mc):
    codes,_=pd.factorize(mc); oh=sp.csr_matrix((np.ones(len(codes)),(codes,np.arange(len(codes)))))
    mm=sp.diags(1/np.asarray(oh.sum(1)).ravel())@oh@X; sm=sp.csr_matrix(mm[codes]); slib=np.asarray(sm.sum(1)).ravel()
    reg=o["region_merged"].astype(str).values; res={}
    for name,col,val,nr,gl in zs.GROUPS:
        g=[gi[x] for x in deseq[(deseq.group==gl)&deseq.hit].gene]; lab=o[col].astype(str).values; num=den=0; rows=[]
        for m,rg in sorted(set(zip(mouse,reg))):
            idx=np.where((mouse==m)&(reg==rg)&(lab==val)&(np.isin(ring,nr)|(ring==">50")))[0]; near=np.isin(ring[idx],nr)
            if near.sum()<zs.MIN_NEAR or (~near).sum()<zs.MIN_FAR: continue
            lc=lfc_lib(X[idx][:,g],near,lib[idx]); lm=lfc_lib(sm[idx][:,g],near,slib[idx])
            rows.append((near.sum(),(np.sign(lc)*lm).sum()/np.abs(lc).sum(), np.abs(lc).mean()))
        w=np.array([x[0] for x in rows],float); res[name]=(round(float(np.average([x[1] for x in rows],weights=w)),2), round(float(np.average([x[2] for x in rows],weights=w)),2))
    return res
out=Path(sys.argv[1]); out.mkdir(exist_ok=True)
for nm,mc in sets.items():
    A=pd.DataFrame({"metacell":mc},index=a.obs_names)
    summ,pur=zs.score_metacells(a,A,genes_path,out)
    k=kept_lib(mc)
    print("\n###",nm,"| groups",len(set(mc)),"| purity",round(float(pur.mean()),2))
    summ["signal_kept_library_norm"]=[k[g][0] for g in summ.group]; summ["mean_abs_log2fc_cells_library_norm"]=[k[g][1] for g in summ.group]
    print(summ[["group","near_cells","enrichment","max_possible","near_in_near_majority","signal_kept","signal_kept_library_norm","mean_abs_log2fc_cells_library_norm"]].to_string(index=False))
