"""Check cell pairs inside the directed spot pairs selected by miniOT-gene+iso."""
import argparse
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import mouse_iso_step2 as iso

RADII = (24,)
OUT = iso.out / 'cells'
KEY = ['ligand', 'receptor', 'sender', 'receiver']


def main():
    spots, types, centers, edges, genes, lr, detection, y = iso.read_inputs()
    parser=argparse.ArgumentParser()
    parser.add_argument('--proportions',type=iso.Path,default=iso.base/'work/calibrated/isoform/proportions.tsv')
    proportions = pd.read_table(parser.parse_args().proportions, index_col=0)
    q = proportions.loc[spots.index, types].to_numpy()
    assert np.isfinite(q).all() and q.min() >= 0 and np.allclose(q.sum(1), 1)
    candidates = iso.screen(q, types, edges, genes, lr, detection, y)
    original = pd.read_table(iso.out / 'candidate_details.tsv')
    pd.testing.assert_frame_equal(candidates.reset_index(drop=True), original)
    cells = pd.read_table(iso.model / 'cells.tsv').set_index('cell_id', verify_integrity=True)
    truth = pd.read_table(iso.model.parent / 'score/cell_truth.tsv').set_index('cell_id', verify_integrity=True)
    assert set(cells.index) == set(truth.index)
    cells = cells.join(truth)
    xy = cells[['x', 'y']].to_numpy() * .5
    spot = spots.index.get_indexer(cells.spot_id)
    assert (spot >= 0).all() and (abs(xy - centers[spot]) <= 50).all()
    x = load_npz(iso.model / 'X.npz').tocsc()
    assert x.shape == (len(cells), y.shape[1])
    labels = cells.cell_type.to_numpy()
    ids = cells.index.to_numpy()
    regions = cells.region.to_numpy()
    left, right = edges.T
    src, dst = np.r_[left, right], np.r_[right, left]
    # Find cell neighbors once, then restrict to the eligible directed spot pairs.
    a, b = cKDTree(xy).query_pairs(max(RADII), output_type='ndarray').T
    a, b = np.r_[a, b], np.r_[b, a]
    dist = np.linalg.norm(xy[a] - xy[b], axis=1)
    n = len(spots)
    pair_codes = spot[a] * n + spot[b]
    summaries, spot_rows, cell_rows = [], [], []
    for row in candidates.itertuples(index=False):
        ligand, receptor, sender, receiver = row[:4]
        key = dict(zip(KEY, row[:4]))
        i, j = genes[ligand], genes[receptor]
        h, k = np.flatnonzero(types == sender)[0], np.flatnonzero(types == receiver)[0]
        lig = y[:, i].toarray().ravel()
        rec = y[:, j].toarray().ravel()
        eligible = (q[src, h] >= .05) & (q[dst, k] >= .05) & (lig[src] > 0) & (rec[dst] > 0)
        u, v = src[eligible], dst[eligible]
        codes = u * n + v
        assert len(codes) == row.edges and len(np.unique(codes)) == len(codes)
        lx, rx = x[:, i].toarray().ravel(), x[:, j].toarray().ravel()
        hit = np.isin(pair_codes, codes) & (labels[a] == sender) & (labels[b] == receiver)
        hit &= (lx[a] > 0) & (rx[b] > 0)
        summary = dict(key, candidate_spot_pairs=len(codes))
        for radius in RADII:
            selected = hit & (dist <= radius)
            summary[f'cell_pairs_{radius}um'] = int(selected.sum())
            summary[f'spot_pairs_{radius}um'] = len(np.unique(pair_codes[selected]))
        summaries.append(summary)
        counts = pd.Series(pair_codes[hit & (dist <= 24)]).value_counts()
        for s, t, code in zip(u, v, codes):
            spot_rows.append(dict(key, source_spot=spots.index[s], target_spot=spots.index[t],
                                  sender_share=q[s,h], receiver_share=q[t,k], ligand_spot_count=lig[s],
                                  receptor_spot_count=rec[t], cell_pairs_24um=counts.get(code,0)))
        for index in np.flatnonzero(hit):
            p, r = a[index], b[index]
            cell_rows.append(dict(key, source_spot=spots.index[spot[p]], target_spot=spots.index[spot[r]],
                                  sender_id=ids[p], receiver_id=ids[r], sender_region=regions[p],
                                  receiver_region=regions[r], ligand_count=lx[p], receptor_count=rx[r],
                                  distance_um=dist[index]))
    summary = pd.DataFrame(summaries)
    pairs = pd.DataFrame(cell_rows).sort_values(['distance_um','sender_id','receiver_id','ligand','receptor'])
    at24 = pairs[pairs.distance_um <= 24]
    assert len(at24) == summary.cell_pairs_24um.sum()
    assert len(at24.drop_duplicates(KEY+['source_spot','target_spot'])) == summary.spot_pairs_24um.sum()
    OUT.mkdir(exist_ok=True)
    for name, table in [('summary', summary), ('spot_pairs', pd.DataFrame(spot_rows)), ('cell_pairs', pairs)]:
        table.to_csv(OUT / (name+'.tsv'), sep='\t', index=False)
    print(summary[summary.cell_pairs_24um>0].to_string(index=False))
    shown = summary[summary.cell_pairs_24um>0].sort_values('cell_pairs_24um', ascending=False)
    fig, ax = plt.subplots(figsize=(11, 7.6), layout='constrained')
    bar_labels = [f"{r.sender} → {r.receiver}   {r.ligand}–{r.receptor}" for r in shown.itertuples()]
    bars = ax.barh(bar_labels, shown.cell_pairs_24um, color='#277f83', height=.62)
    ax.bar_label(bars, padding=3)
    ax.invert_yaxis()
    ax.set_xlabel('Supporting directed cell pairs')
    ax.set_title('Mouse brain | Candidate signals at 24 µm')
    ax.spines[['right','top']].set_visible(False)
    ax.margins(x=.12)
    for ext in ('png','svg'):
        fig.savefig(OUT / ('communication_24um.'+ext), dpi=220)
    plt.close(fig)
    print(summary.iloc[:,4:].sum(),len(at24.drop_duplicates(['sender_id','receiver_id'])))
    print(at24[at24.ligand.eq('Ptn') & at24.receiver.eq('InhibNeuron') & at24.sender.eq('ExciteNeuron')].to_string(index=False))
    # Local graph for the worked example. Show all cells and close pairs inside both spots.
    fig, ax = plt.subplots(figsize=(6,8),layout='constrained')
    keep = cells.spot_id.isin(['4_55','4_56']).to_numpy()
    local = (dist<=24) & keep[a] & keep[b] & (a<b)
    ax.add_collection(LineCollection(xy[np.c_[a[local],b[local]]],colors='#9babbb',linewidths=1.4))
    for name, color in zip(['ExciteNeuron','InhibNeuron','Astro','Oligo','Vasc'],['#2665ab','#d86823','#28977e','#823994','#767482']):
        chosen = keep & (labels==name)
        if chosen.any(): ax.scatter(*xy[chosen].T,s=42,label=name,color=color,zorder=3)
    assert set(labels[keep]) <= {'ExciteNeuron','InhibNeuron','Astro','Oligo','Vasc'}
    for name in ['4_55','4_56']:
        cx,cy=centers[spots.index.get_loc(name)]
        ax.add_patch(plt.Rectangle((cx-50,cy-50),100,100,fill=False,ls='--',ec='#8d9ba8'))
        ax.text(cx-47,cy-43,name,color='#506174')
    if not ((at24.sender_id==81647)&(at24.receiver_id==81521)&(at24.ligand=='Ptn')&(at24.receptor=='Ncl')).any():
        print('Reference example absent, see computed cell_pairs.tsv')
        return
    start,end = xy[cells.index.get_indexer([81647,81521])]
    ax.annotate('',end,start,arrowprops=dict(arrowstyle='-|>',color='#992059',lw=2.5,shrinkA=5,shrinkB=5),zorder=4)
    for pt,label,offset in [(start,'81647  Ptn = 1',(10,-16)),(end,'81521  Ncl = 2',(-88,16))]:
        ax.annotate(label,pt,xytext=offset,textcoords='offset points',color='#992059',bbox=dict(fc='white',ec='none',alpha=.9),zorder=5)
    ax.set(title='Mouse cortex  |  Ptn → Ncl candidate (23.71 µm)',xlabel='x (µm)',ylabel='y (µm)')
    ax.set_aspect('equal')
    ax.invert_yaxis()
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.09),ncol=2,frameon=False)
    fig.savefig(OUT/'cortex_example.png',dpi=200)


if __name__ == '__main__':
    main()
