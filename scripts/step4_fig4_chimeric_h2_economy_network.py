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
from matplotlib.patches import Rectangle

BASE = r'D:\高低缓冲剂\宏基因组'
PIPE_DIR = r'D:\高低缓冲剂\宏基因组分析\Manuscript_Pipeline'
FIG_DIR = os.path.join(PIPE_DIR, 'Figures')
TAB_DIR = os.path.join(PIPE_DIR, 'Tables')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

GRP_ORDER = ['LBC', 'HBC', 'LBI', 'MBI', 'HBI']
GRP_PAL = {'LBC': '#C84B31', 'HBC': '#009E73', 'LBI': '#E69F00', 'MBI': '#6A4C93', 'HBI': '#0072B2'}
GENUS_PAL = [
    '#D9D9D9', '#E76F51', '#00A896', '#E9C46A', '#66B2A8',
    '#F4A261', '#2A9D8F', '#F2CC8F', '#264653', '#E09F7D', '#1D6F63'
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
    'xtick.labelsize': 10.6,
    'ytick.labelsize': 10.6,
    'axes.labelsize': 11.5,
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

bac = pd.read_csv(os.path.join(BASE, 'gtdbtk.bac120.summary.tsv'), sep='\t')[['user_genome', 'classification']]
ar = pd.read_csv(os.path.join(BASE, 'gtdbtk.ar53.summary.tsv'), sep='\t')[['user_genome', 'classification']]
pro = pd.read_csv(os.path.join(BASE, 'pro.tsv'), sep='\t')[['user_genome', 'classification']]
tax = pd.concat([bac, ar, pro], ignore_index=True)
tax['MAG_clean'] = tax['user_genome'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
tax['Genus'] = tax['classification'].fillna('Unclassified').str.split(';').str[5].fillna('Unclassified').str.replace('g__', '', regex=False)
tax = tax.drop_duplicates('MAG_clean').set_index('MAG_clean')

# 2. Panel A: Hydrogenase Genus-Stacked Contributions (7 key hydrogenases)
ghyd = pd.read_csv(os.path.join(BASE, 'genome_hyd.xls'), sep='\t')
ghyd['MAG_clean'] = ghyd['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
ghyd = ghyd[ghyd['MAG_clean'].isin(tpm.index)].drop_duplicates('MAG_clean').copy()
ghyd['Genus'] = tax.reindex(ghyd['MAG_clean'])['Genus'].fillna('Unclassified').values
ghyd_tpm = tpm.loc[ghyd['MAG_clean']].values

FOCAL_HYD = ['FeFeA1', 'FeFeA2', 'FeFeB', 'NiFe1d', 'NiFe4e', 'NiFe3a', 'Fe']
gen_tot_h = pd.Series(dtype=float)
per_hyd_s = {}
for h in FOCAL_HYD:
    w = pd.DataFrame(ghyd_tpm * ghyd[h].values[:, None], columns=sample_cols)
    w['Genus'] = ghyd['Genus'].values
    gs = w.groupby('Genus')[sample_cols].sum()
    per_hyd_s[h] = gs
    gen_tot_h = gen_tot_h.add(gs.mean(axis=1), fill_value=0.0)
top_gen_h = gen_tot_h.drop(labels=['Unclassified'], errors='ignore').sort_values(ascending=False).head(9).index.tolist()
if 'Mitsuokella' not in top_gen_h and 'Mitsuokella' in gen_tot_h.index:
    top_gen_h.append('Mitsuokella')
stack_h = ['Others'] + list(reversed(top_gen_h))

hyd_rec = {}
for h in FOCAL_HYD:
    gs = per_hyd_s[h]; tot_s = gs.sum(axis=0)
    m_mat = pd.DataFrame(index=stack_h, columns=GRP_ORDER, dtype=float)
    sems, tms = {}, {}
    for g in GRP_ORDER:
        cols = grp_cols[g]
        for gen in top_gen_h:
            m_mat.loc[gen, g] = gs.loc[gen, cols].mean() if gen in gs.index else 0.0
        m_mat.loc['Others', g] = gs.loc[gs.index.difference(top_gen_h), cols].sum(axis=0).mean()
        tv = tot_s[cols].values
        tms[g] = tv.mean(); sems[g] = tv.std(ddof=1) / np.sqrt(len(tv))
    hyd_rec[h] = {
        'means': m_mat, 'tot_means': tms, 'sems': sems,
        'p_s1': stats.mannwhitneyu(tot_s[grp_cols['LBC']], tot_s[grp_cols['HBC']]).pvalue,
        'p_lh': stats.mannwhitneyu(tot_s[grp_cols['LBI']], tot_s[grp_cols['HBI']]).pvalue,
        'p_lm': stats.mannwhitneyu(tot_s[grp_cols['LBI']], tot_s[grp_cols['MBI']]).pvalue,
        'p_hm': stats.mannwhitneyu(tot_s[grp_cols['HBI']], tot_s[grp_cols['MBI']]).pvalue,
    }

# 3. Panel B: Chimeric H2 Ratio + Methanogenesis vs Alternative H2 Sinks
hyd_sample = pd.read_csv(os.path.join(BASE, 'hyd1.xls'), sep='\t').set_index('Feature')[sample_cols]
kegg = pd.read_csv(os.path.join(BASE, 'kegg.all.xls'), sep='\t').set_index('Feature')[sample_cols]
kegg_cpm = kegg.div(kegg.sum(axis=0), axis=1) * 1e6
pk = set(kegg_cpm.index)

sink_df = pd.DataFrame(index=sample_cols)
nife1_feats = [f for f in ['NiFe1a','NiFe1b','NiFe1c','NiFe1d','NiFe1e','NiFe1f','NiFe1g','NiFe1h','NiFe1i'] if f in hyd_sample.index]
sink_df['Uptake / Prod\n(NiFe1/FeFe)'] = hyd_sample.loc[nife1_feats].sum(axis=0) / (hyd_sample.loc[['FeFeA1','FeFeA2','FeFeB']].sum(axis=0) + 1e-9)
sink_df['Hydrogenotrophic\n(mcrABG)'] = kegg_cpm.loc[[k for k in ['K00399','K00401','K00402'] if k in pk]].sum(axis=0)
sink_df['Methylotrophic\n(mta/mtb/mtm)'] = kegg_cpm.loc[[k for k in ['K04480','K14080','K14081','K14082','K14083','K14084','K16176','K16177','K16178','K16179'] if k in pk]].sum(axis=0)
sink_df['Acetoclastic\n(cdh)'] = kegg_cpm.loc[[k for k in ['K00193','K00194','K00197'] if k in pk]].sum(axis=0)
sink_df['Nitrate/Nitrite\n(nrfA/narG)'] = kegg_cpm.loc[[k for k in ['K03385','K00370','K00371','K00362'] if k in pk]].sum(axis=0)
sink_df['Sulfate Red.\n(dsrAB)'] = kegg_cpm.loc[[k for k in ['K11180','K11181'] if k in pk]].sum(axis=0)

sink_p_hm = [stats.mannwhitneyu(sink_df.loc[grp_cols['HBI'], c], sink_df.loc[grp_cols['MBI'], c]).pvalue for c in sink_df.columns]

# 4. Panel C (NEW PURE H2-SINK TRACING): Genus Contributors to nrfA/narG & dsrAB!
gk_hdr = pd.read_csv(os.path.join(BASE, 'genome_kegg.xls'), sep='\t', nrows=0).columns.tolist()
sink_kos = [k for k in ['K03385', 'K00370', 'K00371', 'K11180', 'K11181'] if k in gk_hdr]
gk = pd.read_csv(os.path.join(BASE, 'genome_kegg.xls'), sep='\t', usecols=['MAG_ID'] + sink_kos)
gk['MAG_clean'] = gk['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
gk = gk[gk['MAG_clean'].isin(tpm.index)].drop_duplicates('MAG_clean').copy()
gk['Genus'] = tax.reindex(gk['MAG_clean'])['Genus'].fillna('Unclassified').values
gk_tpm = tpm.loc[gk['MAG_clean']].values

def trace_ko_set(kos, top_n=5):
    valid = [k for k in kos if k in gk.columns]
    copies = gk[valid].sum(axis=1).values[:, None]
    w = pd.DataFrame(gk_tpm * copies, columns=sample_cols)
    w['Genus'] = gk['Genus'].values
    gs = w.groupby('Genus')[sample_cols].sum()
    tot_s = gs.sum(axis=0)
    top_g = gs.mean(axis=1).drop(labels=['Unclassified'], errors='ignore').sort_values(ascending=False).head(top_n).index.tolist()
    stk = ['Others'] + list(reversed(top_g))
    m_mat = pd.DataFrame(index=stk, columns=GRP_ORDER, dtype=float)
    sems = {}
    for g in GRP_ORDER:
        cols = grp_cols[g]
        for gen in top_g:
            m_mat.loc[gen, g] = gs.loc[gen, cols].mean() if gen in gs.index else 0.0
        m_mat.loc['Others', g] = gs.loc[gs.index.difference(top_g), cols].sum(axis=0).mean()
        sems[g] = tot_s[cols].std(ddof=1) / np.sqrt(len(cols))
    return m_mat, sems

nrf_mat, nrf_sem = trace_ko_set(['K03385', 'K00370', 'K00371'], top_n=5)
dsr_mat, dsr_sem = trace_ko_set(['K11180', 'K11181'], top_n=5)
nrf_mat.to_csv(os.path.join(TAB_DIR, 'Fig6_TableS12a_nrfA_narG_Genus_Carriers.csv'))
dsr_mat.to_csv(os.path.join(TAB_DIR, 'Fig6_TableS12b_dsrAB_Genus_Carriers.csv'))
print('Top nrfA/narG carriers:', list(reversed(nrf_mat.index[1:])))
print('Top dsrAB carriers:', list(reversed(dsr_mat.index[1:])))

# ==============================================================================
# 5. DRAW PURE HYDROGEN & METHANE FIGURE (MANUSCRIPT FIG. 6)
# ==============================================================================
fig = plt.figure(figsize=(15.4, 12.2))
outer = gridspec.GridSpec(2, 1, figure=fig, height_ratios=[1.15, 1.0], hspace=0.28,
                          left=0.065, right=0.98, top=0.955, bottom=0.055)

# Panel A: Hydrogenase Genus-Stacked Bars
gs_a = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[5.5, 0.45], hspace=0.05)
ax_a = fig.add_subplot(gs_a[0]); ax_ai = fig.add_subplot(gs_a[1])

bar_offsets = np.array([-0.34, -0.18, 0.02, 0.18, 0.34])
bar_w = 0.135; centers = np.arange(len(FOCAL_HYD)) * 1.25
gen_colors = {'Others': GENUS_PAL[0]}
for k, gen in enumerate(reversed(stack_h[1:])):
    gen_colors[gen] = GENUS_PAL[1 + (k % (len(GENUS_PAL) - 1))]

ymax_a = 0.0
for ei, hname in enumerate(FOCAL_HYD):
    c = centers[ei]; r = hyd_rec[hname]; mat = r['means']
    for gi, g in enumerate(GRP_ORDER):
        x = c + bar_offsets[gi]; bot = 0.0
        for gen in stack_h:
            val = mat.loc[gen, g]
            ax_a.bar(x, val, width=bar_w, bottom=bot, color=gen_colors[gen], edgecolor='white', lw=0.45, zorder=3)
            bot += val
        sem = r['sems'][g]
        ax_a.errorbar(x, bot, yerr=sem, fmt='none', ecolor='#333333', elinewidth=0.85, capsize=2.0, zorder=4)
        ymax_a = max(ymax_a, bot + sem)
        ax_ai.add_patch(Rectangle((x - bar_w/2, 0.22), bar_w, 0.56, facecolor=GRP_PAL[g], edgecolor='#222222', lw=0.6))

ax_a.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_a.axvline((centers[2] + centers[3]) / 2, color='#CCCCCC', ls=':', lw=1.1)
ax_a.axvline((centers[4] + centers[5]) / 2, color='#CCCCCC', ls=':', lw=1.1)
ax_a.set_ylim(0, ymax_a * 1.42)
ax_a.set_xlim(centers[0] - 0.65, centers[-1] + 0.65)
ax_ai.set_xlim(centers[0] - 0.65, centers[-1] + 0.65); ax_ai.set_ylim(0, 1); ax_ai.axis('off')

h_tk = ymax_a * 0.018
for ei, hname in enumerate(FOCAL_HYD):
    c = centers[ei]; r = hyd_rec[hname]
    top_s1 = max(r['tot_means']['LBC'] + r['sems']['LBC'], r['tot_means']['HBC'] + r['sems']['HBC'])
    top_s2 = max(r['tot_means'][g] + r['sems'][g] for g in ['LBI', 'MBI', 'HBI'])
    st1 = p_star(r['p_s1'])
    if st1:
        y1 = top_s1 + ymax_a * 0.03
        ax_a.plot([c+bar_offsets[0], c+bar_offsets[0], c+bar_offsets[1], c+bar_offsets[1]], [y1, y1+h_tk, y1+h_tk, y1], lw=0.8, c='#222222')
        ax_a.text(c+(bar_offsets[0]+bar_offsets[1])/2, y1+h_tk, st1, ha='center', va='bottom', fontsize=9.6, fontweight='bold')
    st_hm = p_star(r['p_hm']); st_lm = p_star(r['p_lm'])
    if hname == 'NiFe1d' and st_hm:
        y2 = top_s2 + ymax_a * 0.03
        ax_a.plot([c+bar_offsets[3], c+bar_offsets[3], c+bar_offsets[4], c+bar_offsets[4]], [y2, y2+h_tk, y2+h_tk, y2], lw=0.95, c='#C84B31')
        ax_a.text(c+(bar_offsets[3]+bar_offsets[4])/2, y2+h_tk, f'{st_hm} (MBI>HBI)', ha='center', va='bottom', fontsize=9.4, fontweight='bold', color='#C84B31')
    elif st_lm:
        y2 = top_s2 + ymax_a * 0.03
        ax_a.plot([c+bar_offsets[2], c+bar_offsets[2], c+bar_offsets[3], c+bar_offsets[3]], [y2, y2+h_tk, y2+h_tk, y2], lw=0.85, c='#6A4C93')
        ax_a.text(c+(bar_offsets[2]+bar_offsets[3])/2, y2+h_tk, st_lm, ha='center', va='bottom', fontsize=9.6, fontweight='bold', color='#6A4C93')

ax_a.text(centers[1] + 0.62, ymax_a * 1.15, r'Fermentative $\mathrm{H_2}$ Production', ha='center', fontsize=10.3, fontweight='bold', color='#0072B2')
ax_a.text((centers[3]+centers[4])/2, ymax_a * 1.15, r'Respiratory $\mathrm{H_2}$ Uptake (LBC Legacy)', ha='center', fontsize=10.3, fontweight='bold', color='#C84B31')
ax_a.text((centers[5]+centers[6])/2, ymax_a * 1.15, r'Methanogenic $\mathrm{H_2}$', ha='center', fontsize=10.3, fontweight='bold', color='#555555')
ax_a.set_xticks(centers); ax_a.set_xticklabels(FOCAL_HYD, fontsize=11.8, fontweight='bold'); ax_a.tick_params(axis='x', length=0, pad=5)
ax_a.set_ylabel(r'Hydrogenase Abundance ($\times 10^4$ TPM$\cdot$copy)', fontsize=11.4)
yt = ax_a.get_yticks(); ax_a.set_yticks(yt); ax_a.set_yticklabels([f'{y/1e4:.1f}' if y > 0 else '0' for y in yt])

h_gen = [Rectangle((0, 0), 1, 1, facecolor=gen_colors[g], edgecolor='white', lw=0.4) for g in ['Others'] + list(reversed(stack_h[1:]))]
leg1 = ax_a.legend(h_gen, ['Others'] + list(reversed(stack_h[1:])), title='Genus', title_fontsize=9.8, fontsize=8.9,
                   loc='upper left', bbox_to_anchor=(0.005, 0.99), frameon=True, facecolor='white', edgecolor='#DDDDDD', ncol=2, handlelength=1.1, columnspacing=0.8)
ax_a.add_artist(leg1)
h_grp = [Rectangle((0, 0), 1, 1, facecolor=GRP_PAL[g], edgecolor='#222222', lw=0.6) for g in GRP_ORDER]
ax_a.legend(h_grp, ['LBC (S1)', 'HBC (S1)', 'LBI (S2)', 'MBI (S2)', 'HBI (S2)'], title='Treatment', title_fontsize=9.8, fontsize=9.1,
            loc='upper right', bbox_to_anchor=(0.995, 0.99), frameon=True, facecolor='white', edgecolor='#DDDDDD', ncol=5, handlelength=1.2, columnspacing=0.9)
ax_a.text(-0.055, 1.07, 'a', transform=ax_a.transAxes, fontsize=16.8, fontweight='bold', va='top', ha='left')
ax_a.set_title(r'Chimeric $\mathrm{H_2}$ economy: MBI lowers fermentative FeFeA1 while retaining $\mathit{Mitsuokella}$/$\mathit{Selenomonas}$ NiFe1d',
               loc='left', fontsize=12.2, fontweight='bold', pad=10)

# Row 2: Panel B (Methanogenesis vs Alternative H2 Sinks) & Panel C (nrfA/narG & dsrAB Genus Tracing!)
row2 = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[1], width_ratios=[1.12, 1.05], wspace=0.25)

gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=row2[0], height_ratios=[10.0, 1.0], hspace=0.28)
ax_b = fig.add_subplot(gs_b[0]); ax_bi = fig.add_subplot(gs_b[1])
b_cols = list(sink_df.columns); xb = np.arange(len(b_cols)); wb = 0.24
ax_b.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_b.axhline(1.0, color='#333333', ls='--', lw=0.95, zorder=2)

for j, g in enumerate(['LBI', 'MBI', 'HBI']):
    means, sems = [], []
    for bc in b_cols:
        ref = sink_df.loc[grp_cols['HBI'], bc].mean()
        v = sink_df.loc[grp_cols[g], bc].values / ref
        means.append(v.mean()); sems.append(v.std(ddof=1) / np.sqrt(len(v)))
    pos_j = xb + (j - 1) * wb
    ax_b.bar(pos_j, means, width=wb*0.88, yerr=sems, capsize=2.2, color=GRP_PAL[g],
             edgecolor='#222222', lw=0.55, alpha=0.90, label=f'{g} (S2)', zorder=3, error_kw=dict(ecolor='#333333', elinewidth=0.85))
    for px in pos_j:
        ax_bi.add_patch(Rectangle((px - wb*0.42, 0.22), wb*0.84, 0.56, facecolor=GRP_PAL[g], edgecolor='#222222', lw=0.55))

for i, bc in enumerate(b_cols):
    st = p_star(sink_p_hm[i])
    if st:
        ref = sink_df.loc[grp_cols['HBI'], bc].mean()
        ytop = max(sink_df.loc[grp_cols[g], bc].mean() / ref for g in ['LBI', 'MBI', 'HBI']) + 0.14
        ax_b.plot([i, i, i + wb, i + wb], [ytop, ytop+0.03, ytop+0.03, ytop], lw=0.85, c='#C84B31')
        ax_b.text(i + wb/2, ytop+0.035, st, ha='center', va='bottom', fontsize=10.2, fontweight='bold', color='#C84B31')

ax_b.set_xlim(-0.55, len(b_cols) - 0.45); ax_bi.set_xlim(-0.55, len(b_cols) - 0.45); ax_bi.set_ylim(0, 1); ax_bi.axis('off')
ax_b.set_ylim(0, 1.92); ax_b.set_xticks(xb); ax_b.set_xticklabels(b_cols, fontsize=9.6, fontweight='bold'); ax_b.tick_params(axis='x', length=0, pad=5)
ax_b.set_ylabel('Relative Abundance / Ratio (HBI = 1.0)')
ax_b.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', ncol=3, loc='upper right', fontsize=9.6)
ax_b.text(-0.12, 1.09, 'b', transform=ax_b.transAxes, fontsize=16.8, fontweight='bold', va='top', ha='left')
ax_b.set_title(r'Stage 2 methanogenesis vs competitive $\mathrm{H_2}$ sinks (* = MBI vs HBI)', loc='left', fontsize=12.2, fontweight='bold', pad=10)

# Panel C: Genus-Level Carriers of nrfA/narG (left) and dsrAB (right)
gs_c = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=row2[1], wspace=0.30)
for idx_s, (ax_s, mat_s, sem_s, stitle, ylabel_s) in enumerate([
    (fig.add_subplot(gs_c[0]), nrf_mat, nrf_sem, r'Nitrate/nitrite ($\mathit{nrfA/narG}$)', r'Contribution ($\times 10^4$ TPM$\cdot$copy)'),
    (fig.add_subplot(gs_c[1]), dsr_mat, dsr_sem, r'Sulfate reduction ($\mathit{dsrAB}$)', r'Contribution ($\times 10^3$ TPM$\cdot$copy)')
]):
    scale = 1e4 if idx_s == 0 else 1e3
    pal_s = ['#D9D9D9', '#C84B31', '#00A896', '#E9C46A', '#6A4C93', '#264653']
    bot_s = np.zeros(5)
    for ci, gen in enumerate(mat_s.index):
        v = mat_s.loc[gen, GRP_ORDER].values / scale
        ax_s.bar(range(5), v, bottom=bot_s, width=0.58, color=pal_s[ci % len(pal_s)], edgecolor='white', lw=0.5, label=gen, zorder=3)
        bot_s += v
    s_arr = [sem_s[g] / scale for g in GRP_ORDER]
    ax_s.errorbar(range(5), bot_s, yerr=s_arr, fmt='none', ecolor='#333333', elinewidth=0.85, capsize=2.0, zorder=4)
    ax_s.axvline(1.5, color='#666666', ls='--', lw=0.9)
    ax_s.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
    ax_s.set_xticks(range(5)); ax_s.set_xticklabels(GRP_ORDER, fontsize=10.1, fontweight='bold')
    ax_s.set_ylim(0, max(bot_s + s_arr) * 1.48)
    ax_s.set_ylabel(ylabel_s, fontsize=10.6)
    ax_s.set_title(stitle, loc='left', fontsize=12.0, fontweight='bold', pad=10)
    ax_s.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=8.4, loc='upper left', ncol=1, handlelength=1.0, labelspacing=0.28)
    if idx_s == 0:
        ax_s.text(-0.26, 1.09, 'c', transform=ax_s.transAxes, fontsize=16.8, fontweight='bold', va='top', ha='left')

for ext in ['png', 'pdf', 'svg']:
    fp = os.path.join(FIG_DIR, f'Figure4_Chimeric_H2_Economy_Network.{ext}')
    fig.savefig(fp, dpi=600 if ext == 'png' else 300, bbox_inches='tight')
plt.close()
print('Upgraded pure H2/Methane figure saved successfully!')
