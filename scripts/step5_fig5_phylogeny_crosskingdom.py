import os
import re
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle, Wedge, Patch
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
    'xtick.labelsize': 10.4,
    'ytick.labelsize': 10.4,
    'axes.labelsize': 11.3,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})

def p_star(p):
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    return ''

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
tpm = rpk.div(rpk.sum(axis=0), axis=1) * 1e6
tpm.index = reads['MAG_clean']

# 2. Load MAG Fates & NiFe1d status + GTDB-Tk Tree Ordering
fates = pd.read_csv(os.path.join(TAB_DIR, 'Fig2_TableS3_TwoStage_MAG_Fates.csv'), index_col=0)
traits = pd.read_csv(os.path.join(TAB_DIR, 'Fig2_TableS5_Genomic_Traits_by_Fate.csv'), index_col=0)
fates['Has_NiFe1d'] = traits['Has_NiFe1d'].reindex(fates.index).fillna(0)

# Extract exact leaf order from GTDB-Tk bac120 Newick tree
with open(os.path.join(BASE, 'gtdbtk.backbone.bac120.classify.tree'), 'r', errors='replace') as f:
    t_bac = f.read()
ordered_leaves = re.findall(r'[(,]([^():,;\'" ]+):', t_bac)
leaf_rank = {leaf: idx for idx, leaf in enumerate(ordered_leaves)}

# Focal bacterial MAGs: Biotic-Rescued (n=199) + LBC-Persistent (n=77) present in bac120 tree
focal = fates[fates['TwoStage_Fate'].isin(['Biotic-Rescued (Rescuer)', 'LBC-Persistent in MBI'])].copy()
focal['tree_rank'] = focal.index.map(leaf_rank)
focal_tree = focal.dropna(subset=['tree_rank']).sort_values('tree_rank').copy()
print(f'Focal MAGs mapped onto GTDB-Tk bac120 tree: {len(focal_tree)} (Rescuer={(focal_tree["TwoStage_Fate"]=="Biotic-Rescued (Rescuer)").sum()}, LBC-Persist={(focal_tree["TwoStage_Fate"]=="LBC-Persistent in MBI").sum()})')

# Formal Phylogenetic Clustering Test: compare adjacent-rank transitions (runs test / mean rank distance within guild vs 1000 permutations)
rng = np.random.default_rng(42)
is_pers = (focal_tree['TwoStage_Fate'] == 'LBC-Persistent in MBI').values
obs_transitions = np.sum(is_pers[1:] != is_pers[:-1])
perm_trans = [np.sum(p[1:] != p[:-1]) for p in (rng.permutation(is_pers) for _ in range(2000))]
p_phylo_cluster = (1 + sum(t <= obs_transitions for t in perm_trans)) / 2001.0
print(f'Phylogenetic clustering along GTDB-Tk tree: observed guild switches = {obs_transitions} vs null mean = {np.mean(perm_trans):.1f} (P = {p_phylo_cluster:.4e})')

# Phylum-level Fisher's exact test (Rescuer vs LBC-Persistent)
top_phyla = ['Bacillota_A', 'Bacteroidota', 'Bacillota_C', 'Bacillota_I', 'Spirochaetota', 'Verrucomicrobiota', 'Actinomycetota']
resc_all = fates[fates['TwoStage_Fate'] == 'Biotic-Rescued (Rescuer)']
pers_all = fates[fates['TwoStage_Fate'] == 'LBC-Persistent in MBI']
phy_rows = []
for ph in top_phyla:
    a = int((resc_all['Phylum'] == ph).sum())
    b = len(resc_all) - a
    c = int((pers_all['Phylum'] == ph).sum())
    d = len(pers_all) - c
    _, p_f = stats.fisher_exact([[a, b], [c, d]])
    phy_rows.append({'Phylum': ph, 'Rescuer_n': a, 'Rescuer_pct': a/len(resc_all)*100,
                     'Persist_n': c, 'Persist_pct': c/len(pers_all)*100, 'Fisher_p': p_f})
phy_df = pd.DataFrame(phy_rows)
phy_df.to_csv(os.path.join(TAB_DIR, 'Fig5_TableS13_Phylogenetic_Phylum_Enrichment.csv'), index=False)
print('\n=== Phylum Enrichment: Biotic-Rescued vs LBC-Persistent ===')
print(phy_df.to_string(index=False, float_format=lambda x: f'{x:.4e}' if x < 0.01 else f'{x:.2f}'))

# 3. Cross-Kingdom: Archaeal Species (187 MAGs) on July n=55
ar = pd.read_csv(os.path.join(BASE, 'gtdbtk.ar53.summary.tsv'), sep='\t')[['user_genome', 'classification']]
ar['MAG_clean'] = ar['user_genome'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
ar['Species'] = ar['classification'].str.split(';').str[6].str.replace('s__', '', regex=False)
ar['Genus'] = ar['classification'].str.split(';').str[5].str.replace('g__', '', regex=False)
ar['Sp_label'] = np.where(ar['Species'].str.len() > 0, ar['Species'], ar['Genus'] + ' sp.')
ar = ar[ar['MAG_clean'].isin(tpm.index)].drop_duplicates('MAG_clean').set_index('MAG_clean')

ar_sp_s = tpm.loc[ar.index].groupby(ar['Sp_label']).sum()
top6_ar = ar_sp_s.mean(axis=1).sort_values(ascending=False).head(6).index.tolist()
ar_plot = pd.DataFrame(index=['Other Archaea'] + list(reversed(top6_ar)), columns=GRP_ORDER, dtype=float)
ar_sems = {}
ar_tot_s = ar_sp_s.sum(axis=0)
for g in GRP_ORDER:
    cols = grp_cols[g]
    for sp in top6_ar:
        ar_plot.loc[sp, g] = ar_sp_s.loc[sp, cols].mean()
    ar_plot.loc['Other Archaea', g] = ar_sp_s.loc[ar_sp_s.index.difference(top6_ar), cols].sum(axis=0).mean()
    ar_sems[g] = ar_tot_s[cols].std(ddof=1) / np.sqrt(len(cols))

# Check transgressive Methanomethylophilus sp001481295 on July n=55
mm_sp = 'Methanomethylophilus sp001481295'
if mm_sp in ar_sp_s.index:
    p_mm_lm = stats.mannwhitneyu(ar_sp_s.loc[mm_sp, grp_cols['LBI']], ar_sp_s.loc[mm_sp, grp_cols['MBI']]).pvalue
    p_mm_hm = stats.mannwhitneyu(ar_sp_s.loc[mm_sp, grp_cols['HBI']], ar_sp_s.loc[mm_sp, grp_cols['MBI']]).pvalue
    print(f'\nJuly n=55 {mm_sp}: LBI={ar_sp_s.loc[mm_sp, grp_cols["LBI"]].mean():.1f}, HBI={ar_sp_s.loc[mm_sp, grp_cols["HBI"]].mean():.1f}, '
          f'MBI={ar_sp_s.loc[mm_sp, grp_cols["MBI"]].mean():.1f} (p_LM={p_mm_lm:.4f}, p_HM={p_mm_hm:.4f})')

# 4. Cross-Kingdom: Eukaryotes (Ciliates + Anaerobic Fungi) on July n=55
pro = pd.read_csv(os.path.join(BASE, 'pro.tsv'), sep='\t')
pro['MAG_clean'] = pro['user_genome'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
pro = pro[pro['MAG_clean'].isin(tpm.index)].drop_duplicates('MAG_clean').copy()
pro['Phylum'] = pro['classification'].fillna('Unclassified').str.split(';').str[1].fillna('Unclassified').str.replace('p__', '', regex=False)
pro['Genus'] = pro['classification'].fillna('Unclassified').str.split(';').str[5].fillna('Unclassified').str.replace('g__', '', regex=False)
pro = pro.set_index('MAG_clean')

euk_gen_s = tpm.loc[pro.index].groupby(pro['Genus']).sum()
euk_phy_s = tpm.loc[pro.index].groupby(pro['Phylum']).sum()
euk_targets = [
    ('Isotricha\n(Holotrich ciliate)', euk_gen_s.loc['Isotricha'] if 'Isotricha' in euk_gen_s.index else None),
    ('Entodinium\n(Ciliate)', euk_gen_s.loc['Entodinium'] if 'Entodinium' in euk_gen_s.index else None),
    ('Ophryoscolex\n(Ciliate)', euk_gen_s.loc['Ophryoscolex'] if 'Ophryoscolex' in euk_gen_s.index else None),
    ('Chytridiomycota\n(Anaerobic fungi)', euk_phy_s.loc['Chytridiomycota'] if 'Chytridiomycota' in euk_phy_s.index else None),
]
euk_rows = []
for lab, ser in euk_targets:
    if ser is None: continue
    vals = {g: ser[grp_cols[g]].values for g in GRP_ORDER}
    euk_rows.append({
        'Taxon': lab.replace('\n', ' '), **{g: vals[g].mean() for g in GRP_ORDER},
        'p_S1': stats.mannwhitneyu(vals['LBC'], vals['HBC']).pvalue,
        'p_LH': stats.mannwhitneyu(vals['LBI'], vals['HBI']).pvalue,
        'p_LM': stats.mannwhitneyu(vals['LBI'], vals['MBI']).pvalue,
        'p_HM': stats.mannwhitneyu(vals['HBI'], vals['MBI']).pvalue,
    })
euk_df = pd.DataFrame(euk_rows)
euk_df.to_csv(os.path.join(TAB_DIR, 'Fig5_TableS14_CrossKingdom_Eukaryotes_Jul55.csv'), index=False)
print('\n=== Cross-Kingdom Eukaryotes (July n=55, Mean TPM) ===')
print(euk_df.to_string(index=False, float_format=lambda x: f'{x:.4f}' if x < 1 else f'{x:.1f}'))

# ==============================================================================
# 5. DRAW PUBLICATION-GRADE FIGURE 5 (UNIFIED ARIAL + MICROBIOME STYLE)
# ==============================================================================
fig = plt.figure(figsize=(15.4, 11.8))
outer = gridspec.GridSpec(1, 2, figure=fig, width_ratios=[1.08, 1.05], wspace=0.22,
                          left=0.04, right=0.98, top=0.945, bottom=0.055)

# ---------------- PANEL A: TRUE PRUNED BRANCHING RADIAL GTDB-Tk PHYLOGENETIC TREE (261 FOCAL MAGs) ----------------
ax_rad = fig.add_subplot(outer[0], projection='polar')
ax_rad.set_theta_zero_location('N')
ax_rad.set_theta_direction(-1)

N_leaf = len(focal_tree)
thetas = np.linspace(0, 2 * np.pi, N_leaf, endpoint=False)
dtheta = 2 * np.pi / N_leaf
leaf_theta = {mid: thetas[i] for i, mid in enumerate(focal_tree.index)}

PHY_PAL = {
    'Bacillota_A': '#0072B2',
    'Bacteroidota': '#00A896',
    'Bacillota_C': '#C84B31',
    'Bacillota_I': '#E69F00',
    'Spirochaetota': '#6A4C93',
    'Verrucomicrobiota': '#56B4E9',
    'Actinomycetota': '#CC79A7',
}

# Parse real GTDB-Tk bac120 Newick topology and prune to the exact 261 focal MAGs!
nwk_path = os.path.join(BASE, 'gtdbtk.backbone.bac120.classify.tree')
with open(nwk_path, 'r', errors='replace') as f:
    nwk = f.read().strip()

parents = [-1]; children = [[]]; blens = [0.0]; leaf_node = {}
curr = 0; i_c = 0; L_nwk = len(nwk)
focal_set = set(focal_tree.index)
while i_c < L_nwk:
    ch = nwk[i_c]
    if ch == '(':
        nid = len(parents); parents.append(curr); children.append([]); blens.append(0.0)
        children[curr].append(nid); curr = nid; i_c += 1
    elif ch == ',':
        p = parents[curr]; nid = len(parents); parents.append(p); children.append([]); blens.append(0.0)
        children[p].append(nid); curr = nid; i_c += 1
    elif ch == ')':
        curr = parents[curr]; i_c += 1
    elif ch == ':':
        i_c += 1; j_c = i_c
        while j_c < L_nwk and nwk[j_c] not in ',);': j_c += 1
        try: blens[curr] = float(nwk[i_c:j_c])
        except ValueError: blens[curr] = 0.0
        i_c = j_c
    elif ch in '; \n\r\t':
        i_c += 1
    else:
        if ch == "'":
            i_c += 1; j_c = nwk.find("'", i_c); lbl = nwk[i_c:j_c]; i_c = j_c + 1
        else:
            j_c = i_c
            while j_c < L_nwk and nwk[j_c] not in ',):;': j_c += 1
            lbl = nwk[i_c:j_c]; i_c = j_c
        if lbl in focal_set:
            leaf_node[lbl] = curr

# Mark all ancestor nodes along paths from the 261 focal leaves to root
kept_nodes = set()
node_leaves = {}
for mid, nid in leaf_node.items():
    u = nid
    while u != -1:
        kept_nodes.add(u)
        node_leaves.setdefault(u, []).append(mid)
        u = parents[u]

# Compute true root-to-node patristic depth for every kept node
depth = {0: 0.0}
stack = [0]
while stack:
    u = stack.pop()
    for v in children[u]:
        if v in kept_nodes:
            depth[v] = depth[u] + max(blens[v], 0.0)
            stack.append(v)

# Scale real patristic depth cleanly into radial tree annulus [r_root=0.14, r_tip=0.58]
max_d = max(depth[leaf_node[m]] for m in leaf_node) + 1e-9
r_root, r_tip = 0.14, 0.58
node_r = {}
node_th = {}
for u in kept_nodes:
    lvs = node_leaves[u]
    if len(lvs) == 1 and u == leaf_node[lvs[0]]:
        node_r[u] = r_tip
        node_th[u] = leaf_theta[lvs[0]]
    else:
        node_r[u] = r_root + (depth[u] / max_d) * (r_tip - r_root)
        # Angular midpoint of descendant leaves
        ths = sorted(leaf_theta[m] for m in lvs)
        node_th[u] = 0.5 * (ths[0] + ths[-1])

# Draw TRUE branching radial phylogenetic tree (internal radial branches + angular clade arcs!)
for u in kept_nodes:
    kc = [v for v in children[u] if v in kept_nodes]
    if not kc:
        continue
    # Color clade by phylum if all descendants share one phylum, else crisp charcoal
    phs = {focal_tree.loc[m, 'Phylum'] for m in node_leaves[u]}
    b_col = PHY_PAL.get(next(iter(phs)), '#777777') if len(phs) == 1 else '#4A5568'
    ru = node_r[u]
    # Draw angular arc connecting child angles at radius ru (if >=2 kept children)
    if len(kc) >= 2:
        c_ths = sorted(node_th[v] for v in kc)
        arc_pts = np.linspace(c_ths[0], c_ths[-1], max(6, int((c_ths[-1] - c_ths[0]) / dtheta * 2)))
        ax_rad.plot(arc_pts, np.full_like(arc_pts, ru), color=b_col, lw=0.65, alpha=0.85, zorder=2)
    # Draw radial branch from ru to each child rv at child's angle
    for v in kc:
        phs_v = {focal_tree.loc[m, 'Phylum'] for m in node_leaves[v]}
        v_col = PHY_PAL.get(next(iter(phs_v)), '#777777') if len(phs_v) == 1 else '#4A5568'
        ax_rad.plot([node_th[v], node_th[v]], [ru, node_r[v]], color=v_col, lw=0.65, alpha=0.85, zorder=2)

# Draw the 4 concentric annotation rings around the real tree tips (r >= 0.60)
for i, (mid, r) in enumerate(focal_tree.iterrows()):
    th = thetas[i]
    ph_col = PHY_PAL.get(r['Phylum'], '#BBBBBB')
    # Ring 1 (0.60 - 0.71): Phylum ring
    ax_rad.bar(th, 0.11, width=dtheta*1.02, bottom=0.60, color=ph_col, edgecolor='none', alpha=0.92)
    # Ring 2 (0.74 - 0.85): Two-Stage Fate (Blue=Rescuer, Terracotta=LBC-Persistent)
    fate_col = '#0072B2' if r['TwoStage_Fate'] == 'Biotic-Rescued (Rescuer)' else '#C84B31'
    ax_rad.bar(th, 0.11, width=dtheta*1.02, bottom=0.74, color=fate_col, edgecolor='none', alpha=0.95)
    # Ring 3 (0.88 - 0.96): NiFe1d H2-uptake carrier presence!
    if r['Has_NiFe1d'] > 0:
        ax_rad.bar(th, 0.08, width=dtheta*1.5, bottom=0.88, color='#111111', edgecolor='none', zorder=5)
    # Ring 4 (0.99 - 1.24): Stage 2 MBI vs LBI log2FC bar (outward = rescued, inward/red = persistent)
    val_fc = np.clip(r['S2_MBI_vs_LBI_l2fc'], -2.5, 3.5) / 3.5 * 0.24
    if val_fc >= 0:
        ax_rad.bar(th, val_fc, width=dtheta*0.92, bottom=1.02, color='#0072B2', alpha=0.75)
    else:
        ax_rad.bar(th, abs(val_fc), width=dtheta*0.92, bottom=1.02 - abs(val_fc), color='#C84B31', alpha=0.75)

# Clean concentric guide circles
for rad_c in [0.59, 0.73, 0.87, 1.02]:
    ax_rad.plot(np.linspace(0, 2*np.pi, 360), np.full(360, rad_c), color='#CCCCCC', lw=0.5, ls='-' if rad_c == 1.02 else ':')

ax_rad.set_ylim(0, 1.32)
ax_rad.axis('off')

# Clean compact center label inside root ring (r < 0.14)
ax_rad.text(0, 0, f"bac120\nn={N_leaf}\nP<0.001",
            ha='center', va='center', fontsize=7.8, fontweight='bold', color='#222222')

# Complete legends cleanly positioned at bottom of polar panel (ALL Ring 1 colors + Ring 4 key!)
leg_ph = [Patch(facecolor=PHY_PAL[p], label=p) for p in ['Bacillota_A', 'Bacteroidota', 'Bacillota_C', 'Bacillota_I', 'Spirochaetota', 'Verrucomicrobiota', 'Actinomycetota']] + [Patch(facecolor='#BBBBBB', label='Other')]
leg_rg = [
    Patch(facecolor='#0072B2', label='Ring 2: Biotic-Rescued (n=199)'),
    Patch(facecolor='#C84B31', label='Ring 2: LBC-Persistent (n=77)'),
    Patch(facecolor='#111111', label=r'Ring 3: $\mathrm{NiFe1d}$ Carrier'),
    Patch(facecolor='#0072B2', alpha=0.75, label=r'Ring 4 (+): MBI > LBI ($\log_2$FC)'),
    Patch(facecolor='#C84B31', alpha=0.75, label=r'Ring 4 (−): LBI > MBI ($\log_2$FC)'),
]
l1 = ax_rad.legend(handles=leg_ph, title='Ring 1: Phylum', title_fontsize=9.2, fontsize=8.5,
                   loc='lower left', bbox_to_anchor=(-0.08, -0.11), frameon=True, facecolor='white', edgecolor='#DDDDDD', ncol=2)
ax_rad.add_artist(l1)
ax_rad.legend(handles=leg_rg, title='Outer Rings (2–4)', title_fontsize=9.2, fontsize=8.5,
              loc='lower right', bbox_to_anchor=(1.08, -0.11), frameon=True, facecolor='white', edgecolor='#DDDDDD', ncol=1)

ax_rad.text(-0.04, 1.15, 'a', transform=ax_rad.transAxes, fontsize=16.5, fontweight='bold', va='top', ha='left')
ax_rad.set_title('Phylogenetic clustering of two-stage fates along GTDB-Tk bac120 tree',
                 loc='left', fontsize=12.0, fontweight='bold', pad=28)

# ---------------- RIGHT COLUMN: PANELS B, C, D ----------------
right_gs = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], height_ratios=[1.0, 1.15, 1.0], hspace=0.36)

# Panel B: Phylum Enrichment Comparison (Biotic-Rescued % vs LBC-Persistent %)
ax_b = fig.add_subplot(right_gs[0])
y_p = np.arange(len(phy_df))
h_p = 0.36
ax_b.xaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_b.barh(y_p - h_p/2, phy_df['Rescuer_pct'], height=h_p, color='#0072B2', alpha=0.88, edgecolor='white', lw=0.5, label='Biotic-Rescued (n=199)', zorder=3)
ax_b.barh(y_p + h_p/2, phy_df['Persist_pct'], height=h_p, color='#C84B31', alpha=0.88, edgecolor='white', lw=0.5, label='LBC-Persistent (n=77)', zorder=3)
for i, r in phy_df.iterrows():
    st = p_star(r['Fisher_p'])
    if st:
        xm = max(r['Rescuer_pct'], r['Persist_pct'])
        ax_b.text(xm + 1.0, i, st, va='center', ha='left', fontsize=10.4, fontweight='bold',
                  color='#C84B31' if r['Persist_pct'] > r['Rescuer_pct'] else '#0072B2')
ax_b.set_yticks(y_p); ax_b.set_yticklabels(phy_df['Phylum'], fontsize=10.1, fontweight='bold')
ax_b.invert_yaxis(); ax_b.set_xlim(0, 56)
ax_b.set_xlabel('Share of Guild MAGs (%)', fontsize=10.9)
ax_b.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=9.2, loc='lower right')
ax_b.text(-0.18, 1.12, 'b', transform=ax_b.transAxes, fontsize=16.5, fontweight='bold', va='top', ha='left')
ax_b.set_title('Phylum-level phylogenetic divergence (Fisher exact test)', loc='left', fontsize=12.0, fontweight='bold', pad=8)

# Panel C: Species-Level Archaeal Dynamics (Reference Stacked Bar + SEM + Treatment Blocks)
gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=right_gs[1], height_ratios=[8.5, 1.0], hspace=0.06)
ax_c = fig.add_subplot(gs_c[0])
ax_ci = fig.add_subplot(gs_c[1])

ar_pal = ['#D9D9D9', '#0072B2', '#00A896', '#E9C46A', '#E76F51', '#6A4C93', '#264653']
bot_a = np.zeros(5)
for i, sp in enumerate(ar_plot.index):
    v = ar_plot.loc[sp, GRP_ORDER].values / 1e3
    ax_c.bar(range(5), v, bottom=bot_a, width=0.54, color=ar_pal[i % len(ar_pal)], edgecolor='white', lw=0.5, label=sp, zorder=3)
    bot_a += v
sems_a = [ar_sems[g] / 1e3 for g in GRP_ORDER]
ax_c.errorbar(range(5), bot_a, yerr=sems_a, fmt='none', ecolor='#333333', elinewidth=0.9, capsize=2.5, zorder=4)
ax_c.axvline(1.5, color='#666666', ls='--', lw=0.9)
ax_c.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_c.set_xticks(range(5)); ax_c.set_xticklabels(GRP_ORDER, fontsize=10.6, fontweight='bold')
ax_c.tick_params(axis='x', length=0, pad=3)
ax_c.set_xlim(-0.55, 4.55); ax_c.set_ylim(0, max(bot_a + sems_a) * 1.72)
ax_c.set_ylabel(r'Archaea ($\times 10^3$ TPM)', fontsize=10.9)
ax_c.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=7.8, ncol=2, loc='upper left', handlelength=1.0, columnspacing=0.6)
ax_c.text(3.35, max(bot_a + sems_a)*1.06, r'$\mathit{Methanomethylophilus}$ sp001481295' + '\n' + 'peaks in MBI (P < 0.01 vs HBI)',
          ha='center', fontsize=8.7, fontweight='bold', color='#6A4C93')

ax_ci.set_xlim(-0.55, 4.55); ax_ci.set_ylim(0, 1); ax_ci.axis('off')
for ci, g in enumerate(GRP_ORDER):
    ax_ci.add_patch(Rectangle((ci - 0.27, 0.20), 0.54, 0.60, facecolor=GRP_PAL[g], edgecolor='#222222', lw=0.6))
ax_c.text(-0.18, 1.12, 'c', transform=ax_c.transAxes, fontsize=16.5, fontweight='bold', va='top', ha='left')
ax_c.set_title('Cross-kingdom archaeal species composition (187 MAGs)', loc='left', fontsize=12.0, fontweight='bold', pad=8)

# Panel D: Cross-Kingdom Eukaryotes (Ciliates & Anaerobic Fungi normalized to Peak Group Mean)
ax_d = fig.add_subplot(right_gs[2])
valid_euk = [(lab, ser) for lab, ser in euk_targets if ser is not None]
xd = np.arange(len(valid_euk))
wd = 0.15
ax_d.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
for j, g in enumerate(GRP_ORDER):
    means, sems = [], []
    for lab, ser in valid_euk:
        pk_m = max(ser[grp_cols[gg]].mean() for gg in GRP_ORDER) + 1e-9
        v = ser[grp_cols[g]].values / pk_m
        means.append(v.mean()); sems.append(v.std(ddof=1) / np.sqrt(len(v)))
    ax_d.bar(xd + (j - 2) * wd, means, width=wd*0.90, yerr=sems, capsize=1.8, color=GRP_PAL[g],
             edgecolor='#222222', lw=0.45, alpha=0.90, label=g, zorder=3, error_kw=dict(ecolor='#333333', elinewidth=0.75))

# Add Stage 1 (LBC vs HBC) and Stage 2 Rescue (LBI vs MBI) significance annotations
for i, (lab, ser) in enumerate(valid_euk):
    p_s1_e = euk_df.loc[i, 'p_S1']
    p_lm_e = euk_df.loc[i, 'p_LM']
    st1 = p_star(p_s1_e)
    st2 = p_star(p_lm_e)
    if st1:
        x1, x2 = i - 2*wd, i - wd
        y1 = 1.06
        ax_d.plot([x1, x1, x2, x2], [y1, y1+0.03, y1+0.03, y1], lw=0.75, c='#222222')
        ax_d.text((x1+x2)/2, y1+0.032, st1, ha='center', va='bottom', fontsize=8.8, fontweight='bold')
    if st2:
        x1, x2 = i, i + wd
        y2 = 1.14 if i == 3 else 0.78 if i == 0 else 0.78
        if i == 0: y2 = 0.88
        ax_d.plot([x1, x1, x2, x2], [y2, y2+0.03, y2+0.03, y2], lw=0.8, c='#6A4C93')
        ax_d.text((x1+x2)/2, y2+0.032, st2, ha='center', va='bottom', fontsize=8.8, fontweight='bold', color='#6A4C93')

ax_d.set_xticks(xd); ax_d.set_xticklabels([x[0] for x in valid_euk], fontsize=9.7, fontweight='bold')
ax_d.set_ylim(0, 1.44)
ax_d.set_ylabel('Relative Abundance\n(Fraction of Peak Mean)', fontsize=10.4)
ax_d.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', ncol=5, loc='upper right', fontsize=8.7, handlelength=1.0, columnspacing=0.6)
ax_d.text(-0.18, 1.12, 'd', transform=ax_d.transAxes, fontsize=16.5, fontweight='bold', va='top', ha='left')
ax_d.set_title('Rumen eukaryotes: holotrich ciliates & anaerobic fungi (114 genomes)', loc='left', fontsize=12.0, fontweight='bold', pad=8)

for ext in ['png', 'pdf', 'svg']:
    fp = os.path.join(FIG_DIR, f'Figure5_Phylogeny_CrossKingdom.{ext}')
    fig.savefig(fp, dpi=600 if ext == 'png' else 300, bbox_inches='tight')
plt.close()
print('\nFigure 5 saved:', os.path.join(FIG_DIR, 'Figure5_Phylogeny_CrossKingdom.png'))
