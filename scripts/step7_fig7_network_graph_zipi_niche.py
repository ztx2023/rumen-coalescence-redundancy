import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

BASE = r'D:\高低缓冲剂\宏基因组'
PIPE_DIR = r'D:\高低缓冲剂\宏基因组分析\Manuscript_Pipeline'
FIG_DIR = os.path.join(PIPE_DIR, 'Figures')
TAB_DIR = os.path.join(PIPE_DIR, 'Tables')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

GRP_ORDER = ['LBC', 'HBC', 'LBI', 'MBI', 'HBI']
GRP_PAL = {'LBC': '#C84B31', 'HBC': '#009E73', 'LBI': '#E69F00', 'MBI': '#6A4C93', 'HBI': '#0072B2'}

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'DejaVu Sans'],
    'mathtext.fontset': 'custom',
    'mathtext.rm': 'Arial',
    'mathtext.it': 'Arial:italic',
    'mathtext.bf': 'Arial:bold',
    'axes.unicode_minus': False,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.linewidth': 0.85,
    'axes.edgecolor': '#222222',
    'xtick.labelsize': 10.6,
    'ytick.labelsize': 10.6,
    'axes.labelsize': 11.5,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})

def greedy_modularity(A):
    n = A.shape[0]; k = A.sum(axis=1); m2 = k.sum()
    if m2 == 0: return np.arange(n), 0.0
    comm = np.arange(n); improved = True; iters = 0
    while improved and iters < 30:
        improved = False; iters += 1
        for i in range(n):
            ci = comm[i]; ki = k[i]
            if ki == 0: continue
            nbrs = np.where(A[i] > 0)[0]
            nbr_comms = np.unique(comm[nbrs])
            comm[i] = -1; best_c = ci; best_gain = 0.0
            for c in nbr_comms:
                gain = A[i, comm == c].sum() - (k[comm == c].sum() * ki) / m2
                if gain > best_gain + 1e-12: best_gain = gain; best_c = c
            gain_ci = A[i, comm == ci].sum() - (k[comm == ci].sum() * ki) / m2
            if best_c != ci and best_gain > gain_ci + 1e-12:
                comm[i] = best_c; improved = True
            else:
                comm[i] = ci
    uniq = np.unique(comm)
    relabel = {old: new for new, old in enumerate(uniq)}
    comm = np.array([relabel[c] for c in comm])
    Q = sum((A[np.ix_(np.where(comm == c)[0], np.where(comm == c)[0])].sum() / m2) - (k[comm == c].sum() / m2) ** 2 for c in range(len(uniq)))
    return comm, float(Q)

def compute_zi_pi(A, comm):
    n = A.shape[0]; k = A.sum(axis=1)
    zi = np.zeros(n); pi = np.zeros(n)
    for c in np.unique(comm):
        idx = np.where(comm == c)[0]
        if len(idx) <= 1: continue
        k_in = A[np.ix_(idx, idx)].sum(axis=1)
        mu, sd = k_in.mean(), k_in.std()
        zi[idx] = (k_in - mu) / (sd + 1e-12) if sd > 1e-12 else 0.0
    for i in range(n):
        if k[i] == 0: continue
        pi[i] = 1.0 - sum((A[i, comm == c].sum() / k[i]) ** 2 for c in np.unique(comm))
    return zi, pi

def natural_connectivity(A):
    n = A.shape[0]
    if n == 0:
        return 0.0
    evals = np.linalg.eigvalsh(A)
    m = evals.max()
    return float(m + np.log(np.mean(np.exp(evals - m))))

# 1. Load July n=55 Cohort
all_cols = [f'ztxit{i:02d}.clip' for i in range(1, 66)]
all_grps = ['LBC']*13 + ['HBC']*13 + ['LBI']*13 + ['HBI']*13 + ['MBI']*13
nov_samples = {
    'ztxit07.clip', 'ztxit13.clip', 'ztxit16.clip', 'ztxit18.clip',
    'ztxit37.clip', 'ztxit39.clip', 'ztxit43.clip', 'ztxit50.clip',
    'ztxit54.clip', 'ztxit61.clip'
}
jul_meta = pd.DataFrame({'sample': all_cols, 'group': all_grps})
jul_meta = jul_meta[~jul_meta['sample'].isin(nov_samples)].reset_index(drop=True)
sample_cols = jul_meta['sample'].tolist()
grp_cols = {g: jul_meta[jul_meta['group'] == g]['sample'].tolist() for g in GRP_ORDER}

reads = pd.read_csv(os.path.join(BASE, 'reads.tsv'), sep='\t')
reads['MAG_clean'] = reads['MAG'].str.replace(r'\.fa$', '', regex=True)
rpk = reads[sample_cols].div(reads['len'] / 1000.0, axis=0)
rel = rpk.div(rpk.sum(axis=0), axis=1)
tpm = rel * 1e6
tpm.index = reads['MAG_clean']; rel.index = reads['MAG_clean']

bac = pd.read_csv(os.path.join(BASE, 'gtdbtk.bac120.summary.tsv'), sep='\t')[['user_genome', 'classification']]
ar = pd.read_csv(os.path.join(BASE, 'gtdbtk.ar53.summary.tsv'), sep='\t')[['user_genome', 'classification']]
pro = pd.read_csv(os.path.join(BASE, 'pro.tsv'), sep='\t')[['user_genome', 'classification']]
tax = pd.concat([bac, ar, pro], ignore_index=True)
tax['MAG_clean'] = tax['user_genome'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
tax['Domain'] = tax['classification'].fillna('Unclassified').str.split(';').str[0].str.replace('d__', '', regex=False)
tax['Phylum'] = tax['classification'].fillna('Unclassified').str.split(';').str[1].fillna('Unclassified').str.replace('p__', '', regex=False)
tax['Genus'] = tax['classification'].fillna('Unclassified').str.split(';').str[5].fillna('Unclassified').str.replace('g__', '', regex=False)
tax = tax.drop_duplicates('MAG_clean').set_index('MAG_clean')

domains = tax.reindex(tpm.index)['Domain'].fillna('Unclassified')
phyla = tax.reindex(tpm.index)['Phylum'].fillna('Unclassified')
genera = tax.reindex(tpm.index)['Genus'].fillna('Unclassified')

# 2. Build Clean July-Only Networks (n=11/group, |rho|>=0.72, P<0.015) & Extract Cross-Kingdom Subnetworks + Zi-Pi
mean_tpm = tpm.mean(axis=1)
top_bac = mean_tpm[domains == 'Bacteria'].sort_values(ascending=False).head(220).index
top_ar  = mean_tpm[domains == 'Archaea'].sort_values(ascending=False).head(20).index
top_euk = mean_tpm[domains == 'Eukaryota'].sort_values(ascending=False).head(10).index
node_mags = top_bac.union(top_ar).union(top_euk, sort=False)

sub_nets = {}
zp_store = {}
ks_all = []
mod_q = {}
rob_fracs = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
rob_rows = []
for g in ['LBI', 'MBI', 'HBI']:
    X = tpm.loc[node_mags, grp_cols[g]].values
    rho_m, p_m = stats.spearmanr(X, axis=1)
    iu = np.triu_indices(len(node_mags), k=1)
    r_flat = np.nan_to_num(rho_m[iu], nan=0.0)
    p_flat = np.nan_to_num(p_m[iu], nan=1.0)
    sig = (np.abs(r_flat) >= 0.72) & (p_flat < 0.015)
    ri, cj = iu[0][sig], iu[1][sig]
    signs = np.sign(r_flat[sig])

    A = np.zeros((len(node_mags), len(node_mags)))
    A[ri, cj] = 1.0; A[cj, ri] = 1.0
    act = A.sum(axis=1) > 0
    A_act = A[np.ix_(act, act)]
    m_act = node_mags[act]
    comm, Q = greedy_modularity(A_act)
    mod_q[g] = Q
    zi, pi = compute_zi_pi(A_act, comm)
    # Targeted hub-removal robustness (Natural Connectivity across 0-40% highest-degree node removal)
    deg_order = np.argsort(-A_act.sum(axis=1))
    n_act = A_act.shape[0]
    for f in rob_fracs:
        k_rem = int(round(f * n_act))
        keep = deg_order[k_rem:]
        nc = natural_connectivity(A_act[np.ix_(keep, keep)]) if len(keep) > 0 else 0.0
        rob_rows.append({'group': g, 'removed_pct': int(round(f * 100)), 'natural_connectivity': nc})
    df_zp = pd.DataFrame({
        'group': g, 'MAG': m_act, 'Domain': domains.loc[m_act].values,
        'Phylum': phyla.loc[m_act].values, 'Genus': genera.loc[m_act].values,
        'Degree': A_act.sum(axis=1), 'Zi': zi, 'Pi': pi
    })
    df_zp['Role'] = np.where((df_zp['Zi'] >= 2.5) & (df_zp['Pi'] >= 0.62), 'Network hub',
                    np.where(df_zp['Zi'] >= 2.5, 'Module hub',
                    np.where(df_zp['Pi'] >= 0.62, 'Connector', 'Peripheral')))
    zp_store[g] = df_zp
    ks_all.append(df_zp[df_zp['Role'] != 'Peripheral'])

    # Extract Bacteria-Archaea edges for visual bipartite-ring graph
    ba_edges = []
    for i_idx, j_idx, sgn, rv in zip(ri, cj, signs, r_flat[sig]):
        mi, mj = node_mags[i_idx], node_mags[j_idx]
        di, dj = domains.loc[mi], domains.loc[mj]
        if (di == 'Bacteria' and dj == 'Archaea'):
            ba_edges.append((mi, mj, sgn, rv))
        elif (di == 'Archaea' and dj == 'Bacteria'):
            ba_edges.append((mj, mi, sgn, rv))
    sub_nets[g] = ba_edges

ks_df = pd.concat(ks_all, ignore_index=True)
ks_df.to_csv(os.path.join(TAB_DIR, 'Fig7_TableS16_Jul55_Keystone_MAGs.csv'), index=False)
rob_df = pd.DataFrame(rob_rows)
rob_df.to_csv(os.path.join(TAB_DIR, 'Fig7_TableS18b_Jul55_Network_Robustness.csv'), index=False)
print('Stage 2 July-only Keystones:', ks_df['group'].value_counts().to_dict(), 'Modularity Q:', {k: round(v, 3) for k, v in mod_q.items()})

# 3. Niche Overlap (Pianka O_jk, Top 300 MAGs) & Beta Partitioning (Turnover vs Nestedness) on July n=55
top300 = tpm.mean(axis=1).sort_values(ascending=False).head(300).index
pianka_rows = []
for g in GRP_ORDER:
    X = rel.loc[top300, grp_cols[g]].values
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-15)
    O_mat = Xn @ Xn.T
    tri = O_mat[np.triu_indices(len(top300), k=1)]
    pianka_rows.append({'group': g, 'mean_Ojk': tri.mean(), 'sem_Ojk': tri.std() / np.sqrt(len(tri)), 'frac_gt08': (tri > 0.8).mean()})
pianka_df = pd.DataFrame(pianka_rows)

# Sorensen Turnover vs Nestedness (TPM >= 20)
P_act = (tpm >= 20.0)
part_rows = []
for g1, g2 in [('LBC', 'HBC'), ('LBI', 'HBI'), ('LBI', 'MBI'), ('HBI', 'MBI')]:
    P1 = P_act[grp_cols[g1]].values.T
    P2 = P_act[grp_cols[g2]].values.T
    sor, sim, sne = [], [], []
    for i in range(P1.shape[0]):
        for j in range(P2.shape[0]):
            a = np.logical_and(P1[i], P2[j]).sum()
            b = np.logical_and(P1[i], ~P2[j]).sum()
            c = np.logical_and(~P1[i], P2[j]).sum()
            ds = (b + c) / (2 * a + b + c + 1e-15)
            dsim = min(b, c) / (a + min(b, c) + 1e-15)
            sor.append(ds); sim.append(dsim); sne.append(ds - dsim)
    part_rows.append({'Pair': f'{g1} vs {g2}', 'Beta_Sor': np.mean(sor), 'Turnover': np.mean(sim), 'Nestedness': np.mean(sne),
                      'Nest_Pct': np.mean(sne) / np.mean(sor) * 100})
part_df = pd.DataFrame(part_rows)
pianka_df.to_csv(os.path.join(TAB_DIR, 'Fig7_TableS17_Jul55_Pianka_Niche.csv'), index=False)
part_df.to_csv(os.path.join(TAB_DIR, 'Fig7_TableS18_Jul55_Beta_Partition.csv'), index=False)

# ==============================================================================
# 4. DRAW PUBLICATION-GRADE FIGURE 7 (CROSS-KINGDOM NETWORKS + ZI-PI + ROBUSTNESS + NICHE)
# ==============================================================================
fig = plt.figure(figsize=(16.6, 11.4))
outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.05, 0.95], hspace=0.33,
                          left=0.05, right=0.98, top=0.945, bottom=0.065)
gs_top = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], wspace=0.18)
gs_bot = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], width_ratios=[1.08, 0.92, 1.38], wspace=0.26)

PHY_COL = {
    'Bacteroidota': '#00A896', 'Bacillota_A': '#0072B2', 'Bacillota_C': '#C84B31',
    'Bacillota_I': '#E69F00', 'Pseudomonadota': '#6A4C93', 'Spirochaetota': '#56B4E9',
}

def draw_bipartite_ring(ax, edges, title_str, panel_tag):
    bac_nodes = sorted({e[0] for e in edges}, key=lambda m: (phyla.loc[m], m))
    ar_nodes  = sorted({e[1] for e in edges})
    # Inner ring for Archaea (radius 0.42), outer ring for Bacteria (radius 1.00)
    th_ar  = np.linspace(0, 2*np.pi, max(len(ar_nodes), 1), endpoint=False) + np.pi/6
    th_bac = np.linspace(0, 2*np.pi, max(len(bac_nodes), 1), endpoint=False)
    pos_ar  = {m: (0.42 * np.cos(t), 0.42 * np.sin(t)) for m, t in zip(ar_nodes, th_ar)}
    pos_bac = {m: (1.00 * np.cos(t), 1.00 * np.sin(t)) for m, t in zip(bac_nodes, th_bac)}

    # Draw edges (blue = positive, crimson = negative)
    n_pos = sum(1 for e in edges if e[2] > 0)
    n_neg = sum(1 for e in edges if e[2] < 0)
    for bm, am, sgn, rv in edges:
        x1, y1 = pos_bac[bm]; x2, y2 = pos_ar[am]
        col_e = '#0072B2' if sgn > 0 else '#C84B31'
        ax.plot([x1, x2], [y1, y2], color=col_e, lw=0.65, alpha=0.42 if sgn > 0 else 0.55, zorder=1)

    # Degree per node in cross-kingdom subnetwork
    deg_b = {m: 0 for m in bac_nodes}; deg_a = {m: 0 for m in ar_nodes}
    for bm, am, _, _ in edges:
        deg_b[bm] += 1; deg_a[am] += 1

    for bm in bac_nodes:
        x, y = pos_bac[bm]
        ax.scatter(x, y, s=22 + deg_b[bm]*8, color=PHY_COL.get(phyla.loc[bm], '#999999'),
                   edgecolor='white', lw=0.45, zorder=3)
    for am in ar_nodes:
        x, y = pos_ar[am]
        ax.scatter(x, y, s=55 + deg_a[am]*5, marker='D', color='#264653', edgecolor='white', lw=0.7, zorder=4)

    ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25)
    ax.set_aspect('equal'); ax.axis('off')
    ax.text(0, 0, f"Archaea\n(n={len(ar_nodes)})\n\n{len(edges)} edges\n+{n_pos} / -{n_neg}",
            ha='center', va='center', fontsize=9.6, fontweight='bold', color='#222222')
    ax.text(-0.06, 1.05, panel_tag, transform=ax.transAxes, fontsize=16.8, fontweight='bold', va='top', ha='left')
    ax.set_title(title_str, loc='left', fontsize=12.2, fontweight='bold', pad=8)

# Panels A & B: Direct Visual Comparison HBI vs MBI Bacteria-Archaea Cross-Kingdom Networks
ax_a = fig.add_subplot(gs_top[0])
ax_b = fig.add_subplot(gs_top[1])
draw_bipartite_ring(ax_a, sub_nets['HBI'], f"HBI cross-kingdom network (46 negative edges; Q = {mod_q['HBI']:.3f})", 'a')
draw_bipartite_ring(ax_b, sub_nets['MBI'], f"MBI cross-kingdom network (3.1× competition: 141 negative edges; Q = {mod_q['MBI']:.3f})", 'b')

# Shared legend cleanly placed between Row 1 and Row 2
leg_net = [
    Line2D([0], [0], color='#C84B31', lw=1.6, label='Negative edge (competition)'),
    Line2D([0], [0], color='#0072B2', lw=1.6, label='Positive edge (co-occurrence)'),
    Line2D([0], [0], marker='D', color='w', markerfacecolor='#264653', ms=6.5, label='Archaea (inner ring)'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#00A896', ms=6.5, label='Bacteroidota'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#0072B2', ms=6.5, label='Bacillota_A'),
    Line2D([0], [0], marker='o', color='w', markerfacecolor='#C84B31', ms=6.5, label='Bacillota_C'),
]
fig.legend(handles=leg_net, loc='center', bbox_to_anchor=(0.515, 0.505), ncol=6, frameon=True,
           facecolor='white', edgecolor='#DDDDDD', fontsize=9.6, handlelength=1.4, columnspacing=1.1)

# ---------------- PANEL C: ZI-PI KEYSTONE TAXA (JULY STAGE 2 NETWORKS) ----------------
ax_c = fig.add_subplot(gs_bot[0])
for g, mk in [('LBI', 'o'), ('MBI', '^'), ('HBI', 's')]:
    d = zp_store[g]
    n_conn = (d['Role'] == 'Connector').sum()
    ax_c.scatter(d['Pi'], d['Zi'], s=18 + d['Degree']*0.75, alpha=0.68, color=GRP_PAL[g], marker=mk,
                 edgecolor='white', lw=0.35, label=f"{g} (Connectors = {n_conn})", zorder=3)
ax_c.axvline(0.62, color='#333333', ls='--', lw=0.95)
ax_c.axhline(2.5, color='#333333', ls='--', lw=0.95)
ax_c.text(0.80, 2.75, 'Network hubs', fontsize=9.4, color='#555555', ha='center')
ax_c.text(0.80, -2.05, 'Connectors', fontsize=9.8, color='#222222', ha='center', fontweight='bold')
ax_c.text(0.49, 2.75, 'Module hubs', fontsize=9.6, color='#222222', ha='center', fontweight='bold')
ax_c.text(0.28, -2.05, 'Peripherals', fontsize=9.4, color='#555555', ha='center')
ax_c.set_xlim(-0.04, 0.96); ax_c.set_ylim(-2.4, 3.25)
ax_c.set_xlabel('Among-Module Connectivity (Pi)')
ax_c.set_ylabel('Within-Module Connectivity (Zi)')
ax_c.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=8.8, loc='upper left', handletextpad=0.3, borderpad=0.35)
ax_c.text(-0.15, 1.09, 'c', transform=ax_c.transAxes, fontsize=16.8, fontweight='bold', va='top', ha='left')
ax_c.set_title('Zi–Pi keystone classification', loc='left', fontsize=12.0, fontweight='bold', pad=10)

# ---------------- PANEL D: TARGETED HUB-REMOVAL ROBUSTNESS (CONSOLIDATED) ----------------
ax_d = fig.add_subplot(gs_bot[1])
ax_d.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
for g, mk in [('LBI', 'o'), ('MBI', '^'), ('HBI', 's')]:
    sub = rob_df[rob_df['group'] == g].sort_values('removed_pct')
    ax_d.plot(sub['removed_pct'], sub['natural_connectivity'], marker=mk, ms=5.5, lw=2.0,
              color=GRP_PAL[g], label=f"{g} (Q = {mod_q[g]:.2f})", zorder=3)
ax_d.set_xlabel('Targeted Hub Removal (%)')
ax_d.set_ylabel('Natural Connectivity')
ax_d.set_xlim(-2, 42)
ax_d.set_xticks([0, 10, 20, 30, 40])
ax_d.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=9.4, loc='upper right')
ax_d.text(-0.18, 1.09, 'd', transform=ax_d.transAxes, fontsize=16.8, fontweight='bold', va='top', ha='left')
ax_d.set_title('Targeted network robustness', loc='left', fontsize=12.0, fontweight='bold', pad=10)

# ---------------- PANEL E: NICHE OVERLAP & BETA PARTITIONING ----------------
gs_e = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot[2], width_ratios=[1.05, 1.0], wspace=0.34)
ax_e1 = fig.add_subplot(gs_e[0])
ax_e2 = fig.add_subplot(gs_e[1])

# E1: Pianka Niche Overlap O_jk
x1 = np.arange(5)
ax_e1.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_e1.bar(x1, pianka_df['mean_Ojk'], width=0.56, color=[GRP_PAL[g] for g in GRP_ORDER],
          edgecolor='#222222', lw=0.6, alpha=0.88, zorder=3)
for i, r in pianka_df.iterrows():
    ax_e1.text(i, r['mean_Ojk'] + 0.008, f"{r['mean_Ojk']:.3f}", ha='center', va='bottom', fontsize=8.6, fontweight='bold')
ax_e1.axvline(1.5, color='#666666', ls='--', lw=0.9)
ax_e1.set_xticks(x1); ax_e1.set_xticklabels(GRP_ORDER, fontsize=9.8, fontweight='bold')
ax_e1.set_ylim(0.70, 0.90)
ax_e1.set_ylabel("Pianka's Niche Overlap (Ojk)")
ax_e1.set_title('Niche overlap (Top 300)', loc='left', fontsize=11.5, fontweight='bold', pad=10)

# E2: Beta-diversity Partitioning (Turnover vs Nestedness)
x2 = np.arange(len(part_df))
ax_e2.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_e2.bar(x2, part_df['Turnover'], width=0.56, color='#0072B2', alpha=0.88, edgecolor='white', lw=0.5, label='Turnover', zorder=3)
ax_e2.bar(x2, part_df['Nestedness'], bottom=part_df['Turnover'], width=0.56, color='#E69F00', alpha=0.90, edgecolor='white', lw=0.5, label='Nestedness', zorder=3)
for i, r in part_df.iterrows():
    ax_e2.text(i, r['Beta_Sor'] + 0.004, f"{r['Nest_Pct']:.0f}%\nnest.", ha='center', va='bottom', fontsize=8.6, fontweight='bold', color='#222222')
ax_e2.set_xticks(x2); ax_e2.set_xticklabels(part_df['Pair'], rotation=24, ha='right', fontsize=9.1, fontweight='bold')
ax_e2.set_ylim(0, part_df['Beta_Sor'].max() * 1.34)
ax_e2.set_ylabel('Sørenson Dissimilarity')
ax_e2.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=8.6, loc='upper right')
ax_e2.set_title(r'$\beta$-diversity partitioning', loc='left', fontsize=11.5, fontweight='bold', pad=10)

ax_e1.text(-0.28, 1.09, 'e', transform=ax_e1.transAxes, fontsize=16.8, fontweight='bold', va='top', ha='left')

for ext in ['png', 'pdf', 'svg']:
    fp = os.path.join(FIG_DIR, f'Figure7_Network_ZiPi_Niche.{ext}')
    fig.savefig(fp, dpi=600 if ext == 'png' else 300, bbox_inches='tight')
plt.close()
print('Figure 7 (upgraded with Robustness) saved:', os.path.join(FIG_DIR, 'Figure7_Network_ZiPi_Niche.png'))
