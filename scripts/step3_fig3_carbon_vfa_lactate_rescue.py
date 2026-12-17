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
from matplotlib.patches import Ellipse, Rectangle

BASE = r'D:\高低缓冲剂\宏基因组'
PIPE_DIR = r'D:\高低缓冲剂\宏基因组分析\Manuscript_Pipeline'
FIG_DIR = os.path.join(PIPE_DIR, 'Figures')
TAB_DIR = os.path.join(PIPE_DIR, 'Tables')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

GRP_ORDER = ['LBC', 'HBC', 'LBI', 'MBI', 'HBI']
GRP_PAL = {
    'LBC': '#C84B31',
    'HBC': '#009E73',
    'LBI': '#E69F00',
    'MBI': '#6A4C93',
    'HBI': '#0072B2',
}

GENUS_PAL = [
    '#D9D9D9',  # Others (bottom)
    '#E76F51',  # warm coral-orange
    '#00A896',  # bright teal
    '#E9C46A',  # warm gold
    '#66B2A8',  # soft sage-teal
    '#F4A261',  # sandy apricot
    '#2A9D8F',  # medium teal
    '#F2CC8F',  # pale wheat
    '#264653',  # deep slate-teal
    '#E09F7D',  # muted peach
    '#1D6F63',  # forest teal
]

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
    'xtick.labelsize': 10.8,
    'ytick.labelsize': 10.6,
    'axes.labelsize': 11.8,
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

# 2. Load CAZyme Differential Table (from Step 3) & Substrate Guilds
cdf = pd.read_csv(os.path.join(TAB_DIR, 'Fig3_TableS6_CAZyme_Jul55_Differential.csv'))
resc_cazy = cdf[(cdf['FDR_S1'] < 0.05) & (cdf['S1_l2fc'] > 0.15) &
                (cdf['FDR_LH'] < 0.05) & (cdf['LH_l2fc'] > 0.15) &
                (cdf['FDR_LM'] < 0.05) & (cdf['LM_l2fc'] > 0.10)].sort_values('HBI', ascending=False)
top_cazy = resc_cazy.head(11).copy()
if 'GH5_1' not in top_cazy['Feature'].values and 'GH5_1' in cdf['Feature'].values:
    top_cazy = pd.concat([top_cazy, cdf[cdf['Feature'] == 'GH5_1']], ignore_index=True)

cazy = pd.read_csv(os.path.join(BASE, 'dbCAN-HMMdb-V11.hmm.xls'), sep='\t').set_index('Feature')[sample_cols]
cazy_cpm = cazy.div(cazy.sum(axis=0), axis=1) * 1e6
base_fam = pd.Series(cazy.index, index=cazy.index).str.replace(r'\.hmm$', '', regex=True).str.replace(r'_\d+$', '', regex=True)

SUB_GUILDS = {
    'Cellulose': {'GH5', 'GH6', 'GH8', 'GH9', 'GH44', 'GH45', 'GH48', 'GH124'},
    'Hemicellulose': {'GH10', 'GH11', 'GH26', 'GH30', 'GH43', 'GH51', 'GH53', 'GH67', 'GH74', 'GH115', 'CE1', 'CE2', 'CE4', 'CE6', 'CE7'},
    'Pectin': {'GH28', 'GH78', 'GH88', 'GH105', 'PL1', 'PL9', 'PL11', 'CE8', 'CE12'},
    'Starch': {'GH13', 'GH14', 'GH15', 'GH57', 'GH77', 'GH97'},
    'Oligosacch.': {'GH1', 'GH2', 'GH3', 'GH29', 'GH31', 'GH32', 'GH35', 'GH36', 'GH38', 'GH39', 'GH42'},
}
guild_s = pd.DataFrame(index=sample_cols)
for gname, fset in SUB_GUILDS.items():
    matched = base_fam[base_fam.isin(fset)].index.tolist()
    guild_s[gname] = cazy_cpm.loc[matched].sum(axis=0).values
guild_s['Fibro/Starch'] = (guild_s['Cellulose'] + guild_s['Hemicellulose']) / (guild_s['Starch'] + 1e-6)

# 3. Load MAG TPM, Taxonomy & Key VFA/Lactate Enzymes (9 flagship enzymes!)
reads = pd.read_csv(os.path.join(BASE, 'reads.tsv'), sep='\t')
reads['MAG_clean'] = reads['MAG'].str.replace(r'\.fa$', '', regex=True)
rpk = reads[sample_cols].div(reads['len'] / 1000.0, axis=0)
tpm = rpk.div(rpk.sum(axis=0), axis=1) * 1e6
tpm.index = reads['MAG_clean']

bac = pd.read_csv(os.path.join(BASE, 'gtdbtk.bac120.summary.tsv'), sep='\t')[['user_genome', 'classification']]
ar = pd.read_csv(os.path.join(BASE, 'gtdbtk.ar53.summary.tsv'), sep='\t')[['user_genome', 'classification']]
pro = pd.read_csv(os.path.join(BASE, 'pro.tsv'), sep='\t')[['user_genome', 'classification']]
tax = pd.concat([bac, ar, pro], ignore_index=True)
tax['MAG_clean'] = tax['user_genome'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
tax['Genus'] = tax['classification'].fillna('Unclassified').str.split(';').str[5].fillna('Unclassified').str.replace('g__', '', regex=False)
tax = tax.drop_duplicates('MAG_clean').set_index('MAG_clean')

FOCAL_ENZYMES = [
    ('pta',  'K00625'),
    ('ackA', 'K00925'),
    ('bcd',  'K00248'),
    ('buk',  'K00929'),
    ('atoD', 'K01034'),
    ('ldhA', 'K03778'),
    ('lutA', 'K18928'),
    ('pct',  'K01026'),
    ('MUT',  'K01847'),
]
gk = pd.read_csv(os.path.join(BASE, 'genome_kegg.xls'), sep='\t', usecols=['MAG_ID'] + [k for _, k in FOCAL_ENZYMES])
gk['MAG_clean'] = gk['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
gk = gk[gk['MAG_clean'].isin(tpm.index)].drop_duplicates('MAG_clean').copy()
gk['Genus'] = tax.reindex(gk['MAG_clean'])['Genus'].fillna('Unclassified').values
gk_tpm = tpm.loc[gk['MAG_clean']].values

gen_totals = pd.Series(dtype=float)
per_enz_s = {}
for ename, ko in FOCAL_ENZYMES:
    w = pd.DataFrame(gk_tpm * gk[ko].values[:, None], columns=sample_cols)
    w['Genus'] = gk['Genus'].values
    gs = w.groupby('Genus')[sample_cols].sum()
    per_enz_s[ename] = gs
    gen_totals = gen_totals.add(gs.mean(axis=1), fill_value=0.0)
top_genera = gen_totals.drop(labels=['Unclassified'], errors='ignore').sort_values(ascending=False).head(10).index.tolist()
stack_order = ['Others'] + list(reversed(top_genera))

enz_rec = {}
for ename, ko in FOCAL_ENZYMES:
    gs = per_enz_s[ename]
    tot_s = gs.sum(axis=0)
    m_mat = pd.DataFrame(index=stack_order, columns=GRP_ORDER, dtype=float)
    sems, tms = {}, {}
    for g in GRP_ORDER:
        cols = grp_cols[g]
        for gen in top_genera:
            m_mat.loc[gen, g] = gs.loc[gen, cols].mean() if gen in gs.index else 0.0
        m_mat.loc['Others', g] = gs.loc[gs.index.difference(top_genera), cols].sum(axis=0).mean()
        tv = tot_s[cols].values
        tms[g] = tv.mean(); sems[g] = tv.std(ddof=1) / np.sqrt(len(tv))
    enz_rec[ename] = {
        'means': m_mat, 'tot_means': tms, 'sems': sems,
        'p_s1': stats.mannwhitneyu(tot_s[grp_cols['LBC']], tot_s[grp_cols['HBC']]).pvalue,
        'p_lh': stats.mannwhitneyu(tot_s[grp_cols['LBI']], tot_s[grp_cols['HBI']]).pvalue,
        'p_lm': stats.mannwhitneyu(tot_s[grp_cols['LBI']], tot_s[grp_cols['MBI']]).pvalue,
    }

# ==============================================================================
# 4. DRAW UNIFIED MICROBIOME-STYLE FIGURE 3 (ROW 1: CAZYME + Neff & GUILDS; ROW 2: VFA/LACTATE)
# ==============================================================================
fig = plt.figure(figsize=(15.4, 12.6))
outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.0, 1.25], hspace=0.26,
                          left=0.065, right=0.98, top=0.955, bottom=0.035)

# ---------------- ROW 1: PANEL A (CAZYME RESCUE HEATMAP + Neff) & PANEL B (SUBSTRATE GUILDS) ----------------
row1 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0], width_ratios=[1.15, 1.0], wspace=0.24)

# Panel A: Heatmap + Neff + Treatment color blocks + Colorbar
gs_a = gridspec.GridSpecFromSubplotSpec(3, 5, subplot_spec=row1[0], height_ratios=[10.5, 0.75, 0.65], hspace=0.14, wspace=0.07)
ax_hm  = fig.add_subplot(gs_a[0, :4])
ax_nf  = fig.add_subplot(gs_a[0, 4], sharey=ax_hm)
ax_ai  = fig.add_subplot(gs_a[1, :4])
ax_cb  = fig.add_subplot(gs_a[2, :4])

# Custom warm-terracotta to teal diverging colormap matching reference palette
from matplotlib.colors import LinearSegmentedColormap
cmap_ref = LinearSegmentedColormap.from_list('teal_coral', ['#264653', '#2A9D8F', '#F7F7F7', '#F4A261', '#C84B31'])

mat_c = top_cazy[GRP_ORDER].values
Zc = (mat_c - mat_c.mean(axis=1, keepdims=True)) / (mat_c.std(axis=1, keepdims=True) + 1e-9)
im = ax_hm.imshow(Zc, aspect='auto', cmap=cmap_ref, vmin=-1.65, vmax=1.65)
ax_hm.axvline(1.5, color='white', lw=2.2, ls='--')
ax_hm.set_xticks(range(5)); ax_hm.set_xticklabels(GRP_ORDER, fontsize=11.0, fontweight='bold')
ax_hm.tick_params(axis='x', length=0, pad=3)
ax_hm.set_yticks(range(len(top_cazy)))
ax_hm.set_yticklabels(top_cazy['Feature'].values, fontsize=10.3, fontweight='bold')
for i, r in top_cazy.iterrows():
    st = p_star(r['FDR_LM'])
    ax_hm.text(3, i, st, ha='center', va='center', fontsize=9.8, fontweight='bold',
               color='white' if Zc[i, 3] > 0.55 else '#111111')

# Treatment color blocks directly under heatmap columns
ax_ai.set_xlim(-0.5, 4.5); ax_ai.set_ylim(0, 1); ax_ai.axis('off')
for ci, g in enumerate(GRP_ORDER):
    ax_ai.add_patch(Rectangle((ci - 0.36, 0.15), 0.72, 0.70, facecolor=GRP_PAL[g], edgecolor='#222222', lw=0.65))

cbar = plt.colorbar(im, cax=ax_cb, orientation='horizontal')
cbar.set_label('Row Z-score (Relative CAZyme CPM)', fontsize=9.8)
cbar.ax.tick_params(labelsize=9.4)

# Neff bar track aligned row-by-row
neff_vals = top_cazy['N_eff'].fillna(0).values
y_c = np.arange(len(top_cazy))
ax_nf.barh(y_c, neff_vals, height=0.62, color='#00A896', alpha=0.88, edgecolor='#1D6F63', lw=0.5)
for i, nv in enumerate(neff_vals):
    ax_nf.text(nv + 3.0, i, f'{nv:.0f}', va='center', ha='left', fontsize=9.1, color='#222222', fontweight='bold')
ax_nf.set_xlim(0, max(neff_vals) * 1.38)
ax_nf.set_xlabel(r'$N_{\mathrm{eff}}$', fontsize=10.8, fontweight='bold')
ax_nf.tick_params(axis='y', left=False, labelleft=False)
ax_nf.spines['left'].set_visible(False)

ax_hm.text(-0.18, 1.09, 'a', transform=ax_hm.transAxes, fontsize=16.8, fontweight='bold', va='top', ha='left')
ax_hm.set_title(f'Biotic-rescued CAZymes (n={len(resc_cazy)}) & carrier redundancy (* = MBI vs LBI)',
                loc='left', fontsize=12.4, fontweight='bold', pad=10)

# Panel B: Substrate-Targeted CAZyme Guilds (Stage 2 LBI vs MBI vs HBI, clean reference bar+SEM style)
gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=row1[1], height_ratios=[11.0, 0.9], hspace=0.06)
ax_b = fig.add_subplot(gs_b[0])
ax_bi = fig.add_subplot(gs_b[1])

g_cols_plot = ['Cellulose', 'Hemicellulose', 'Pectin', 'Starch', 'Oligosacch.', 'Fibro/Starch']
xb = np.arange(len(g_cols_plot))
w_b = 0.24
ax_b.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_b.axhline(1.0, color='#444444', ls='--', lw=0.95, zorder=2)

for j, g in enumerate(['LBI', 'MBI', 'HBI']):
    means, sems = [], []
    for gc_name in g_cols_plot:
        ref = guild_s.loc[grp_cols['HBI'], gc_name].mean()
        v = guild_s.loc[grp_cols[g], gc_name].values / ref
        means.append(v.mean()); sems.append(v.std(ddof=1) / np.sqrt(len(v)))
    pos_j = xb + (j - 1) * w_b
    ax_b.bar(pos_j, means, width=w_b*0.88, yerr=sems, capsize=2.2, color=GRP_PAL[g],
             edgecolor='#222222', lw=0.55, alpha=0.90, label=f'{g} (S2)', zorder=3,
             error_kw=dict(ecolor='#333333', elinewidth=0.85))
    for px in pos_j:
        ax_bi.add_patch(Rectangle((px - w_b*0.42, 0.22), w_b*0.84, 0.56, facecolor=GRP_PAL[g], edgecolor='#222222', lw=0.55))

# Significance brackets (LBI vs MBI)
for i, gc_name in enumerate(g_cols_plot):
    p_lm = stats.mannwhitneyu(guild_s.loc[grp_cols['LBI'], gc_name], guild_s.loc[grp_cols['MBI'], gc_name]).pvalue
    st = p_star(p_lm)
    if st:
        ref = guild_s.loc[grp_cols['HBI'], gc_name].mean()
        ytop = max(guild_s.loc[grp_cols[g], gc_name].mean() / ref for g in ['LBI', 'MBI', 'HBI']) + 0.045
        ax_b.plot([i - w_b, i - w_b, i, i], [ytop, ytop+0.015, ytop+0.015, ytop], lw=0.8, c='#222222')
        ax_b.text(i - w_b/2, ytop+0.016, st, ha='center', va='bottom', fontsize=9.8, fontweight='bold')

ax_b.set_xlim(-0.55, len(g_cols_plot) - 0.45)
ax_bi.set_xlim(-0.55, len(g_cols_plot) - 0.45); ax_bi.set_ylim(0, 1); ax_bi.axis('off')
ax_b.set_ylim(0.82, 1.24)
ax_b.set_xticks(xb); ax_b.set_xticklabels(g_cols_plot, fontsize=10.6, fontweight='bold')
ax_b.tick_params(axis='x', length=0, pad=5)
ax_b.set_ylabel('Relative Guild Abundance (HBI = 1.0)')
ax_b.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', ncol=3, loc='upper right', fontsize=9.6)
ax_b.text(-0.14, 1.09, 'b', transform=ax_b.transAxes, fontsize=16.8, fontweight='bold', va='top', ha='left')
ax_b.set_title('Stage 2 substrate-targeted CAZyme guilds (MBI resets to HBI)', loc='left', fontsize=12.4, fontweight='bold', pad=10)

# ---------------- ROW 2: PANEL C (VFA & LACTATE GENUS-STACKED PATHWAY BARS + FLOW DIAGRAM) ----------------
gs_c = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[1], height_ratios=[5.0, 0.45, 1.75], hspace=0.06)
ax_c_bar = fig.add_subplot(gs_c[0])
ax_c_ind = fig.add_subplot(gs_c[1])
ax_c_pw  = fig.add_subplot(gs_c[2])

bar_offsets = np.array([-0.34, -0.18, 0.02, 0.18, 0.34])
bar_w = 0.135
centers = np.arange(len(FOCAL_ENZYMES)) * 1.25
gen_colors = {'Others': GENUS_PAL[0]}
for k, gen in enumerate(reversed(stack_order[1:])):
    gen_colors[gen] = GENUS_PAL[1 + (k % (len(GENUS_PAL) - 1))]

ymax_c = 0.0
for ei, (ename, _) in enumerate(FOCAL_ENZYMES):
    c = centers[ei]; r = enz_rec[ename]; mat = r['means']
    for gi, g in enumerate(GRP_ORDER):
        x = c + bar_offsets[gi]; bot = 0.0
        for gen in stack_order:
            h = mat.loc[gen, g]
            ax_c_bar.bar(x, h, width=bar_w, bottom=bot, color=gen_colors[gen], edgecolor='white', lw=0.45, zorder=3)
            bot += h
        sem = r['sems'][g]
        ax_c_bar.errorbar(x, bot, yerr=sem, fmt='none', ecolor='#333333', elinewidth=0.85, capsize=2.0, zorder=4)
        ymax_c = max(ymax_c, bot + sem)
        ax_c_ind.add_patch(Rectangle((x - bar_w/2, 0.22), bar_w, 0.56, facecolor=GRP_PAL[g], edgecolor='#222222', lw=0.6))

ax_c_bar.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_c_bar.axvline((centers[1] + centers[2]) / 2, color='#CCCCCC', ls=':', lw=1.0)
ax_c_bar.axvline((centers[4] + centers[5]) / 2, color='#CCCCCC', ls=':', lw=1.0)
ax_c_bar.set_ylim(0, ymax_c * 1.44)
ax_c_bar.set_xlim(centers[0] - 0.65, centers[-1] + 0.65)
ax_c_ind.set_xlim(centers[0] - 0.65, centers[-1] + 0.65); ax_c_ind.set_ylim(0, 1); ax_c_ind.axis('off')

# Significance brackets
h_tk = ymax_c * 0.018
for ei, (ename, _) in enumerate(FOCAL_ENZYMES):
    c = centers[ei]; r = enz_rec[ename]
    top_s1 = max(r['tot_means']['LBC'] + r['sems']['LBC'], r['tot_means']['HBC'] + r['sems']['HBC'])
    top_s2 = max(r['tot_means'][g] + r['sems'][g] for g in ['LBI', 'MBI', 'HBI'])
    st1 = p_star(r['p_s1'])
    if st1:
        y1 = top_s1 + ymax_c * 0.03
        x1, x2 = c + bar_offsets[0], c + bar_offsets[1]
        ax_c_bar.plot([x1, x1, x2, x2], [y1, y1+h_tk, y1+h_tk, y1], lw=0.8, c='#222222')
        ax_c_bar.text((x1+x2)/2, y1+h_tk, st1, ha='center', va='bottom', fontsize=9.6, fontweight='bold')
    st_lh = p_star(r['p_lh']); st_lm = p_star(r['p_lm'])
    if st_lh:
        y2 = top_s2 + ymax_c * 0.03
        x1, x2 = c + bar_offsets[2], c + bar_offsets[4]
        ax_c_bar.plot([x1, x1, x2, x2], [y2, y2+h_tk, y2+h_tk, y2], lw=0.8, c='#222222')
        ax_c_bar.text((x1+x2)/2, y2+h_tk, st_lh, ha='center', va='bottom', fontsize=9.6, fontweight='bold')
    elif st_lm:
        y2 = top_s2 + ymax_c * 0.03
        x1, x2 = c + bar_offsets[2], c + bar_offsets[3]
        ax_c_bar.plot([x1, x1, x2, x2], [y2, y2+h_tk, y2+h_tk, y2], lw=0.8, c='#6A4C93')
        ax_c_bar.text((x1+x2)/2, y2+h_tk, st_lm, ha='center', va='bottom', fontsize=9.6, fontweight='bold', color='#6A4C93')

ax_c_bar.set_xticks(centers); ax_c_bar.set_xticklabels([e for e, _ in FOCAL_ENZYMES], fontsize=11.8, fontweight='bold')
ax_c_bar.tick_params(axis='x', length=0, pad=5)
ax_c_bar.set_ylabel(r'Relative Abundance ($\times 10^5$ TPM$\cdot$copy)', fontsize=11.4)
yt = ax_c_bar.get_yticks(); ax_c_bar.set_yticks(yt)
ax_c_bar.set_yticklabels([f'{y/1e5:.1f}' if y > 0 else '0' for y in yt])

# Legends in Panel C
h_gen = [Rectangle((0, 0), 1, 1, facecolor=gen_colors[g], edgecolor='white', lw=0.4)
         for g in ['Others'] + list(reversed(stack_order[1:]))]
l_gen = ['Others'] + list(reversed(stack_order[1:]))
leg_g = ax_c_bar.legend(h_gen, l_gen, title='Genus', title_fontsize=9.6, fontsize=8.5,
                        loc='upper left', bbox_to_anchor=(0.005, 0.99), frameon=True,
                        facecolor='white', edgecolor='#DDDDDD', ncol=2, handlelength=1.0, columnspacing=0.7, labelspacing=0.32)
ax_c_bar.add_artist(leg_g)

h_grp = [Rectangle((0, 0), 1, 1, facecolor=GRP_PAL[g], edgecolor='#222222', lw=0.6) for g in GRP_ORDER]
ax_c_bar.legend(h_grp, ['LBC (S1)', 'HBC (S1)', 'LBI (S2)', 'MBI (S2)', 'HBI (S2)'],
                title='Treatment', title_fontsize=9.8, fontsize=9.1,
                loc='upper right', bbox_to_anchor=(0.995, 0.99), frameon=True,
                facecolor='white', edgecolor='#DDDDDD', ncol=5, handlelength=1.2, columnspacing=0.9)

ax_c_bar.text(-0.055, 1.08, 'c', transform=ax_c_bar.transAxes, fontsize=16.8, fontweight='bold', va='top', ha='left')
ax_c_bar.set_title('VFA & lactate metabolic enzymes: genus-resolved rescue & cryptic carrier turnover',
                   loc='left', fontsize=12.6, fontweight='bold', pad=10)

# Pathway ovals aligned cleanly under Panel C
ax_c_pw.set_xlim(centers[0] - 0.65, centers[-1] + 0.65)
ax_c_pw.set_ylim(-0.88, 0.68); ax_c_pw.axis('off')

modules_c = [
    [(centers[0]-0.22, 'Acetyl-CoA', '#0072B2', 0.62), (centers[1]+0.22, 'Acetate', '#0072B2', 0.62)],
    [(centers[2]-0.10, 'Crotonoyl-CoA', '#00A896', 0.78), (centers[3], 'Butanoyl-CoA', '#00A896', 0.78), (centers[4]+0.10, 'Butyrate', '#00A896', 0.74)],
    [(centers[5]-0.05, 'D-Lactate', '#C84B31', 0.72), (centers[6]+0.15, 'Lactate Util', '#E69F00', 0.74), (centers[7]+0.10, 'Acrylate', '#6A4C93', 0.70), (centers[8]+0.15, 'Propionate', '#009E73', 0.74)],
]
for mod in modules_c:
    for i, (mx, mname, col_m, ow) in enumerate(mod):
        ax_c_pw.add_patch(Ellipse((mx, 0.28), width=ow, height=0.36, facecolor=col_m, edgecolor='#222222', lw=0.7, alpha=0.90, zorder=3))
        ax_c_pw.text(mx, -0.02, mname, ha='center', va='top', fontsize=10.0, fontweight='bold', color='#111111')
        if i < len(mod) - 1:
            xs = mx + ow/2 + 0.03; xe = mod[i+1][0] - mod[i+1][3]/2 - 0.03
            ax_c_pw.annotate('', xy=(xe, 0.28), xytext=(xs, 0.28),
                             arrowprops=dict(arrowstyle='-|>', color='#333333', lw=1.2, mutation_scale=10), zorder=2)

ax_c_pw.text((centers[0]+centers[1])/2, -0.62, 'Acetate rescue (pta / ackA)', ha='center', va='top', fontsize=10.6, fontweight='bold', color='#0072B2')
ax_c_pw.text(centers[3], -0.62, 'Butyrate cryptic turnover (bcd / buk / atoD)', ha='center', va='top', fontsize=10.6, fontweight='bold', color='#007A6E')
ax_c_pw.text((centers[5]+centers[8])/2, -0.62, 'Lactate cross-feeding & propionate axes (ldhA / lutA / pct / MUT)', ha='center', va='top', fontsize=10.6, fontweight='bold', color='#C84B31')

for ext in ['png', 'pdf', 'svg']:
    fp = os.path.join(FIG_DIR, f'Figure3_Carbon_VFA_Lactate_Rescue.{ext}')
    fig.savefig(fp, dpi=600 if ext == 'png' else 300, bbox_inches='tight')
plt.close()
print('Unified Microbiome-style Figure 3 saved successfully!')
