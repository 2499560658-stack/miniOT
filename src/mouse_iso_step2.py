"""Direct regional analysis, miniOT-gene+iso only. No truth or other methods."""
from pathlib import Path
import argparse
import pandas as pd
import numpy as np
import h5py
from scipy.sparse import load_npz
from scipy.spatial import cKDTree
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

base=Path(__file__).resolve().parent.parent
model=base/'work/grid_200/model'
out=base/'work/step2'
def read_inputs():
    spots=pd.read_table(model/'spots.tsv',index_col='spot_id')
    cells=pd.read_table(model/'cells.tsv')
    types=np.unique(cells.cell_type)
    xy=spots[['center_x','center_y']].values*.5
    edges=cKDTree(xy).query_pairs(100.00001,output_type='ndarray')
    if len(edges)!=4577 or len(spots)!=2494: raise ValueError('Wrong grid')
    genes=pd.read_table(model/'genes.tsv').gene_id
    with h5py.File(base/'data/Sample1_cellbin_adjusted.h5ad','r') as f:
        g=f['raw/var/real_gene_name']
        names=g['categories'].asstr()[:]
        lut={i:names[c] for i,c in zip(f['raw/var/_index'].asstr()[:],g['codes'][:]) if c>=0}
    sy=genes.map(lut)
    keep=sy.notna() & ~sy.duplicated(keep=False)
    ix=dict(zip(sy[keep],np.flatnonzero(keep)))
    lr=[(l,r) for l,r in pd.read_csv(base/'data/mouse_secreted.csv').values if l in ix and r in ix]
    X=load_npz(model/'X.npz').tocsr()
    Y=load_npz(model/'Y_gene.npz').tocsc()
    if X.shape!=(len(cells),len(genes)) or Y.shape!=(len(spots),len(genes)): raise ValueError('Axes')
    X.eliminate_zeros()
    det=np.stack([X[cells.cell_type.values==t].getnnz(axis=0)/(cells.cell_type==t).sum() for t in types])
    print('Measured single-gene secreted pairs',len(lr),'spots',len(xy),'edges',len(edges),flush=True)
    return spots,types,xy,edges,ix,lr,det,Y

def screen(q,types,edges,ix,lr,det,Y):
    u,v=edges.T
    a,b=np.r_[u,v],np.r_[v,u]
    rows=[]
    for l,r in lr:
        i,j=ix[l],ix[r]
        ok=(Y[:,i].toarray().ravel()[a]>0)&(Y[:,j].toarray().ravel()[b]>0)
        if ok.sum()<5: continue
        s,t=a[ok],b[ok]
        for h in np.flatnonzero(det[:,i]>=.05):
            for k in np.flatnonzero(det[:,j]>=.05):
                use=(q[s,h]>=.05)&(q[t,k]>=.05)
                n=int(use.sum())
                if n<5: continue
                ns,nt=len(np.unique(s[use])),len(np.unique(t[use]))
                if min(ns,nt)>=5:
                    rows.append([l,r,types[h],types[k],n,ns,nt])
    return pd.DataFrame(rows,columns=['ligand','receptor','sender','receiver','edges','source_spots','target_spots']).sort_values(
        ['edges','ligand','receptor','sender','receiver'],ascending=[False,True,True,True,True])

def draw(q,types,xy,edges,res,folder):
    folder.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'svg.fonttype':'none','font.size':10,'text.color':'#162f43','axes.labelcolor':'#162f43'})
    def save(fig,name):
        for ext in ['png','svg']:
            fig.savefig(folder/(name+'.'+ext),bbox_inches='tight',dpi=300,facecolor='white')
        plt.close(fig)
    colors=np.array(['#237c83','#a38c59','#bb5587','#2767a7','#b43e36','#e78830','#8757ae','#68a445','#877c94','#587687'])
    fig,ax=plt.subplots(figsize=(9,8))
    ax.add_collection(LineCollection(xy[edges],colors='#adbbc6',linewidths=.65))
    idx=q.argmax(1)
    ax.scatter(*xy.T,c=colors[idx],s=13,edgecolors='white',linewidths=.2)
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.axis('off')
    ax.set_title('Mouse brain  |  Spatial adjacency',fontsize=15,pad=23)
    ax.text(.5,1.002,'miniOT-gene+iso   /   2,494 spots   /   4,577 shared edges',transform=ax.transAxes,ha='center')
    ax.legend(handles=[Line2D([],[],marker='o',ls='',color=colors[i],label=t+' ('+str((idx==i).sum())+')') for i,t in enumerate(types)],
              loc='center left',bbox_to_anchor=(1,.5),frameon=False,title='Dominant type (spots)')
    ax.plot([.05,.05+500/np.ptp(ax.get_xlim())],[.02,.02],transform=ax.transAxes,color='#172f45',lw=2)
    ax.text(.05,.038,'500 µm',transform=ax.transAxes)
    save(fig,'01_spatial_adjacency')
    res.to_csv(folder/'candidate_details.tsv',sep='\t',index=False)
    fig,ax=plt.subplots(figsize=(9,6.5),layout='constrained')
    if len(res):
        top=res.drop_duplicates(['ligand','receptor']).head(15).iloc[::-1]
        y=np.arange(len(top))
        ax.barh(y,top.edges,color='#277f83',height=.6)
        ax.set_yticks(y,[f'{a} → {b}     {l} → {r}' for l,r,a,b in top.iloc[:,:4].values])
        for i,n in enumerate(top.edges): ax.text(n+top.edges.max()*.015,i,str(n),va='center')
        ax.set_xlim(0,top.edges.max()*1.15)
        ax.spines[['right','top','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
        ax.set_xlabel('Supporting directed spot pairs')
    else:
        ax.text(.5,.5,'No pairs passed the pre-set filters',ha='center')
        ax.axis('off')
    ax.set_title('Mouse brain  |  Candidate ligand–receptor signals',fontsize=14,pad=30)
    ax.text(.5,1.015,'miniOT-gene+iso   /   strongest type pair per ligand–receptor pair   /   up to 15 shown',ha='center',transform=ax.transAxes,fontsize=9)
    save(fig,'02_candidate_signals')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--proportions',type=Path,default=base/'work/calibrated/isoform/proportions.tsv')
    path=parser.parse_args().proportions
    spots,types,xy,edges,ix,lr,det,Y=read_inputs()
    df=pd.read_table(path,index_col=0)
    if not df.index.is_unique or set(df.index)!=set(spots.index) or set(df.columns)!=set(types):
        raise ValueError('Spot or cell type mismatch')
    q=df.loc[spots.index,types].to_numpy(float)
    if not np.isfinite(q).all() or q.min()<0 or not np.allclose(q.sum(1),1,atol=1e-6): raise ValueError('Invalid proportions')
    res=screen(q,types,edges,ix,lr,det,Y)
    draw(q,types,xy,edges,res,out)
    print('MOUSE_ISO_STEP2_DONE',len(res),'candidates',out)

if __name__=='__main__':
    main()
