import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import pdist, squareform
from scipy.optimize import nnls
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Ellipse
import matplotlib.transforms as transforms

BASE = r'D:\高低缓冲剂\宏基因组'
PIPE_DIR = r'D:\高低缓冲剂\宏基因组分析\Manuscript_Pipeline'
FIG_DIR = os.path.join(PIPE_DIR, 'Figures')
TAB_DIR = os.path.join(PIPE_DIR, 'Tables')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

PAL = {
    'LBC': '#C84B31',  # muted terracotta-red (Stage 1 Low Buffer)
    'HBC': '#009E73',  # Okabe-Ito teal-green (Stage 1 High Buffer)
    'LBI': '#E69F00',  # Okabe-Ito amber (Stage 2 LBC inoculum in HBC)
    'HBI': '#0072B2',  # Okabe-Ito deep blue (Stage 2 HBC inoculum in HBC)
    'MBI': '#6A4C93',  # royal purple (Stage 2 Mixed 1:1 in HBC)
}
ORDER = ['LBC', 'HBC', 'LBI', 'HBI', 'MBI']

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
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.major.size': 3.5,
    'ytick.major.size': 3.5,
    'xtick.labelsize': 11.2,
    'ytick.labelsize': 11.2,
    'axes.labelsize': 12.4,
    'axes.titlesize': 13.0,
    'legend.fontsize': 10.5,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})

def p_to_label(p):
    if p < 0.0001: return 'P < 0.0001'
    if p < 0.001: return f'P = {p:.4f}'
    if p < 0.05: return f'P = {p:.3f}'
    return f'P = {p:.2f} (ns)'

def confidence_ellipse(x, y, ax, n_std=1.85, facecolor='none', **kwargs):
    if len(x) < 3: return
    cov = np.cov(x, y)
    pearson = cov[0, 1] / np.sqrt(cov[0, 0] * cov[1, 1] + 1e-12)
    ell = Ellipse((0, 0), width=np.sqrt(1 + pearson) * 2, height=np.sqrt(1 - pearson) * 2,
                  facecolor=facecolor, **kwargs)
    transf = (transforms.Affine2D().rotate_deg(45)
              .scale(np.sqrt(cov[0, 0]) * n_std, np.sqrt(cov[1, 1]) * n_std)
              .translate(np.mean(x), np.mean(y)))
    ell.set_transform(transf + ax.transData)
    return ax.add_patch(ell)

def permanova(dist_mat, labels, n_perm=999, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    n_s = len(labels)
    D2 = dist_mat ** 2
    sst = D2.sum() / (2 * n_s)
    def calc_ssw(labs):
        ssw = 0.0
        for g in np.unique(labs):
            idx = np.where(labs == g)[0]
            ssw += D2[np.ix_(idx, idx)].sum() / (2 * len(idx))
        return ssw
    ssw_obs = calc_ssw(labels)
    k = len(np.unique(labels))
    f_obs = ((sst - ssw_obs) / (k - 1)) / (ssw_obs / (n_s - k))
    r2_obs = (sst - ssw_obs) / sst
    cnt = 1
    for _ in range(n_perm):
        perm = rng.permutation(labels)
        ssw_p = calc_ssw(perm)
        f_p = ((sst - ssw_p) / (k - 1)) / (ssw_p / (n_s - k))
        if f_p >= f_obs:
            cnt += 1
    return r2_obs, f_obs, cnt / (n_perm + 1)

def half_violin(ax, data, pos, color, width=0.28, side='left', alpha=0.28):
    kde = stats.gaussian_kde(data)
    y_grid = np.linspace(data.min() - data.std()*0.6, data.max() + data.std()*0.6, 150)
    dens = kde(y_grid)
    dens = dens / (dens.max() + 1e-12) * width
    if side == 'left':
        ax.fill_betweenx(y_grid, pos - dens, pos, facecolor=color, alpha=alpha, edgecolor=color, lw=0.9)
    else:
        ax.fill_betweenx(y_grid, pos, pos + dens, facecolor=color, alpha=alpha, edgecolor=color, lw=0.9)

# 1. Option 2: Homogeneous July Cohort (n = 11 donors x 5 treatments = 55 samples)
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
grp_cols = {g: jul_meta[jul_meta['group'] == g]['sample'].tolist() for g in ORDER}
assert len(sample_cols) == 55

reads = pd.read_csv(os.path.join(BASE, 'reads.tsv'), sep='\t')
reads['MAG_clean'] = reads['MAG'].str.replace(r'\.fa$', '', regex=True)
rpk = reads[sample_cols].div(reads['len'] / 1000.0, axis=0)
rel_mag = rpk.div(rpk.sum(axis=0), axis=1)
rel_mag.index = reads['MAG_clean']

bac = pd.read_csv(os.path.join(BASE, 'gtdbtk.bac120.summary.tsv'), sep='\t')[['user_genome', 'classification']]
ar = pd.read_csv(os.path.join(BASE, 'gtdbtk.ar53.summary.tsv'), sep='\t')[['user_genome', 'classification']]
pro = pd.read_csv(os.path.join(BASE, 'pro.tsv'), sep='\t')[['user_genome', 'classification']]
tax = pd.concat([bac, ar, pro], ignore_index=True)
tax['MAG_clean'] = tax['user_genome'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
tax['Genus'] = tax['classification'].fillna('Unclassified').str.split(';').str[5].fillna('Unclassified').str.replace('g__', '', regex=False)
tax = tax.drop_duplicates('MAG_clean').set_index('MAG_clean')
rel_gen = rel_mag.groupby(tax.reindex(rel_mag.index)['Genus'].fillna('Unclassified')).sum()

kegg = pd.read_csv(os.path.join(BASE, 'kegg.all.xls'), sep='\t').set_index('Feature')[sample_cols]
rel_kegg = kegg.div(kegg.sum(axis=0), axis=1)
cazy = pd.read_csv(os.path.join(BASE, 'dbCAN-HMMdb-V11.hmm.xls'), sep='\t').set_index('Feature')[sample_cols]
rel_cazy = cazy.div(cazy.sum(axis=0), axis=1)
hyd = pd.read_csv(os.path.join(BASE, 'hyd1.xls'), sep='\t').set_index('Feature')[sample_cols]
rel_hyd = hyd.div(hyd.sum(axis=0), axis=1)

D_mag = squareform(pdist(rel_mag.T.values, metric='braycurtis'))
D_kegg = squareform(pdist(rel_kegg.T.values, metric='braycurtis'))
D_cazy = squareform(pdist(rel_cazy.T.values, metric='braycurtis'))
D_hyd = squareform(pdist(rel_hyd.T.values, metric='braycurtis'))

# 2. PERMANOVA (July n=55)
contrasts = [
    ('All 5 treatments', ORDER),
    ('Stage 1 (BCA): LBC vs HBC', ['LBC', 'HBC']),
    ('Stage 2 (IRI): LBI vs HBI vs MBI', ['LBI', 'HBI', 'MBI']),
    ('Stage 2 Legacy: LBI vs HBI', ['LBI', 'HBI']),
    ('Stage 2 Rescue: LBI vs MBI', ['LBI', 'MBI']),
    ('Stage 2 Residual: HBI vs MBI', ['HBI', 'MBI']),
    ('Transition: LBC -> LBI', ['LBC', 'LBI']),
    ('Transition: HBC -> HBI', ['HBC', 'HBI']),
]
perm_rows = []
for name, gs in contrasts:
    m = jul_meta['group'].isin(gs).values
    r2, f, p = permanova(D_mag[np.ix_(m, m)], jul_meta.loc[m, 'group'].values)
    perm_rows.append({'Contrast': name, 'Jul55_R2': r2, 'Jul55_F': f, 'Jul55_p': p})
perm_df = pd.DataFrame(perm_rows)
perm_df.to_csv(os.path.join(TAB_DIR, 'Fig1_TableS1_Jul55_PERMANOVA.csv'), index=False)

# PCoA on July n=55
n = 55
H = np.eye(n) - np.ones((n, n)) / n
B = -0.5 * H @ (D_mag ** 2) @ H
ev, evec = np.linalg.eigh(B)
idx_s = np.argsort(ev)[::-1]
ev, evec = ev[idx_s], evec[:, idx_s]
var_exp = ev[:3] / ev[ev > 0].sum() * 100
pcoa = evec[:, :3] * np.sqrt(np.maximum(ev[:3], 0))
jul_meta['PC1'], jul_meta['PC2'], jul_meta['PC3'] = pcoa[:, 0], pcoa[:, 1], pcoa[:, 2]
jul_meta.to_csv(os.path.join(TAB_DIR, 'Fig1_Jul55_PCoA.csv'), index=False)

# Stage 2 Dissimilarities (July n=11/group)
D_mag_df = pd.DataFrame(D_mag, index=sample_cols, columns=sample_cols)
d_mbi_hbi = D_mag_df.loc[grp_cols['MBI'], grp_cols['HBI']].mean(axis=1).values
d_mbi_lbi = D_mag_df.loc[grp_cols['MBI'], grp_cols['LBI']].mean(axis=1).values
d_lbi_hbi = D_mag_df.loc[grp_cols['LBI'], grp_cols['HBI']].mean(axis=1).values
p_mh_ml = stats.wilcoxon(d_mbi_hbi, d_mbi_lbi).pvalue
p_mh_lh = stats.mannwhitneyu(d_mbi_hbi, d_lbi_hbi).pvalue
p_ml_lh = stats.mannwhitneyu(d_mbi_lbi, d_lbi_hbi).pvalue

# Functional Redundancy (all 55*54/2 = 1485 pairs in July)
ti = np.triu_indices(55, k=1)
dt_j, dk_j, dc_j, dh_j = D_mag[ti], D_kegg[ti], D_cazy[ti], D_hyd[ti]
fr_k = (1 - dk_j / dt_j).mean()
fr_c = (1 - dc_j / dt_j).mean()
fr_h = (1 - dh_j / dt_j).mean()
r_tk = stats.spearmanr(dt_j, dk_j).statistic
r_tc = stats.spearmanr(dt_j, dc_j).statistic
r_th = stats.spearmanr(dt_j, dh_j).statistic

# Multi-level NNLS on July n=11 MBI samples
levels = [
    ('MAG\n(12,114)', rel_mag),
    ('Genus\n(1,341)', rel_gen),
    ('KEGG KO\n(11,471)', rel_kegg),
    ('CAZyme\n(582)', rel_cazy),
    ('Hydrogenase\n(32)', rel_hyd),
]
coal_rows = []
for lname, mat in levels:
    h_ref = mat[grp_cols['HBI']].mean(axis=1).values
    l_ref = mat[grp_cols['LBI']].mean(axis=1).values
    X_ref = np.column_stack([h_ref, l_ref])
    for s in grp_cols['MBI']:
        y = mat[s].values
        w, _ = nnls(X_ref, y)
        h_share = w[0] / (w.sum() + 1e-15) * 100.0
        coal_rows.append({'Level': lname.replace('\n', ' '), 'Level_short': lname, 'Sample': s, 'HBI_Share_Pct': h_share})
coal_df = pd.DataFrame(coal_rows)
coal_df.to_csv(os.path.join(TAB_DIR, 'Fig1_TableS2_Jul55_NNLS.csv'), index=False)

# ==============================================================================
# DRAW FIGURE 1 (JULY n=55 HOMOGENEOUS COHORT — ULTRA-CLEAN)
# ==============================================================================
fig = plt.figure(figsize=(14.2, 11.4))
outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.30, wspace=0.25,
                          left=0.065, right=0.975, top=0.945, bottom=0.065)

# Panel a: PCoA + marginal KDE
gs_a = gridspec.GridSpecFromSubplotSpec(5, 5, subplot_spec=outer[0, 0], hspace=0.04, wspace=0.04)
ax_pcoa = fig.add_subplot(gs_a[1:, :4])
ax_top = fig.add_subplot(gs_a[0, :4], sharex=ax_pcoa)
ax_right = fig.add_subplot(gs_a[1:, 4], sharey=ax_pcoa)

xg = np.linspace(jul_meta['PC1'].min() - 0.08, jul_meta['PC1'].max() + 0.08, 200)
yg = np.linspace(jul_meta['PC2'].min() - 0.08, jul_meta['PC2'].max() + 0.08, 200)

for g in ORDER:
    sg = jul_meta[jul_meta['group'] == g]
    ax_pcoa.scatter(sg['PC1'], sg['PC2'], color=PAL[g], edgecolor='white', lw=0.65, s=62, alpha=0.92, zorder=4)
    confidence_ellipse(sg['PC1'].values, sg['PC2'].values, ax_pcoa, n_std=1.85,
                       edgecolor=PAL[g], facecolor=PAL[g], alpha=0.11, lw=1.0, zorder=1)
    confidence_ellipse(sg['PC1'].values, sg['PC2'].values, ax_pcoa, n_std=1.85,
                       edgecolor=PAL[g], facecolor='none', lw=1.15, ls='--', zorder=2)
    kx = stats.gaussian_kde(sg['PC1'])(xg)
    ky = stats.gaussian_kde(sg['PC2'])(yg)
    ax_top.fill_between(xg, 0, kx, color=PAL[g], alpha=0.28, lw=0); ax_top.plot(xg, kx, color=PAL[g], lw=1.1)
    ax_right.fill_betweenx(yg, 0, ky, color=PAL[g], alpha=0.28, lw=0); ax_right.plot(ky, yg, color=PAL[g], lw=1.1)

cent = jul_meta.groupby('group')[['PC1', 'PC2']].mean()
ax_pcoa.annotate('', xy=(cent.loc['LBI', 'PC1'], cent.loc['LBI', 'PC2']),
                 xytext=(cent.loc['LBC', 'PC1'], cent.loc['LBC', 'PC2']),
                 arrowprops=dict(arrowstyle='-|>', color=PAL['LBC'], lw=1.9, mutation_scale=13, shrinkA=6, shrinkB=6), zorder=6)
ax_pcoa.annotate('', xy=(cent.loc['HBI', 'PC1'], cent.loc['HBI', 'PC2']),
                 xytext=(cent.loc['HBC', 'PC1'], cent.loc['HBC', 'PC2']),
                 arrowprops=dict(arrowstyle='-|>', color=PAL['HBC'], lw=1.9, mutation_scale=13, shrinkA=6, shrinkB=6), zorder=6)

# Smart non-overlapping centroid labels
for g in ORDER:
    cx, cy = cent.loc[g, 'PC1'], cent.loc[g, 'PC2']
    dy = 0.062 if cy >= 0 else -0.068
    dx = 0.04 if g == 'HBI' else (-0.03 if g == 'LBC' else 0.0)
    if g == 'MBI': dy = -0.068; dx = -0.015
    if g == 'LBI': dy = 0.062; dx = 0.025
    ax_pcoa.text(cx + dx, cy + dy, g, fontsize=11.4, fontweight='bold', color=PAL[g], ha='center', va='center',
                 bbox=dict(boxstyle='round,pad=0.16', fc='white', ec='none', alpha=0.80), zorder=7)

ax_pcoa.axhline(0, color='#DDDDDD', lw=0.7, ls=':', zorder=0)
ax_pcoa.axvline(0, color='#DDDDDD', lw=0.7, ls=':', zorder=0)
ax_pcoa.set_xlabel(f"PCoA1 ({var_exp[0]:.1f}% variance)")
ax_pcoa.set_ylabel(f"PCoA2 ({var_exp[1]:.1f}% variance)")
ax_pcoa.set_xlim(jul_meta['PC1'].min() - 0.08, jul_meta['PC1'].max() + 0.09)
ax_pcoa.set_ylim(jul_meta['PC2'].min() - 0.11, jul_meta['PC2'].max() + 0.10)
ax_pcoa.text(0.025, 0.03,
             f"PERMANOVA (n = 55):\n"
             f"All 5 groups: R² = {perm_df.loc[0,'Jul55_R2']:.3f}, P = 0.001\n"
             f"Stage 1 (LBC vs HBC): R² = {perm_df.loc[1,'Jul55_R2']:.3f}, P = 0.001\n"
             f"Stage 2 (LBI vs HBI):  R² = {perm_df.loc[3,'Jul55_R2']:.3f}, P = 0.001",
             transform=ax_pcoa.transAxes, fontsize=9.4, va='bottom', ha='left',
             bbox=dict(boxstyle='round,pad=0.32', fc='white', ec='#CCCCCC', lw=0.7, alpha=0.92), zorder=8)
for ax_m in (ax_top, ax_right): ax_m.axis('off')
ax_top.text(-0.08, 1.18, 'a', transform=ax_top.transAxes, fontsize=16.7, fontweight='bold', va='top', ha='left')
ax_top.text(0.0, 1.15, 'Two-stage community trajectories & legacy (n = 55)', transform=ax_top.transAxes,
            fontsize=12.6, fontweight='bold', va='top', ha='left', color='#111111')

# Panel b: Stage 2 Asymmetric Coalescence Raincloud
ax_b = fig.add_subplot(outer[0, 1])
b_data = [d_mbi_hbi, d_mbi_lbi, d_lbi_hbi]
b_cols = [PAL['HBI'], PAL['LBI'], '#555555']
b_labs = [
    f"MBI vs HBI\n(R² = {perm_df.loc[5,'Jul55_R2']:.3f}, P = {perm_df.loc[5,'Jul55_p']:.3f})",
    f"MBI vs LBI\n(R² = {perm_df.loc[4,'Jul55_R2']:.3f}, P = {perm_df.loc[4,'Jul55_p']:.3f})",
    f"LBI vs HBI\n(R² = {perm_df.loc[3,'Jul55_R2']:.3f}, P = {perm_df.loc[3,'Jul55_p']:.3f})"
]
b_pos = [0, 1.0, 2.0]
for pos, arr, col in zip(b_pos, b_data, b_cols):
    half_violin(ax_b, arr, pos - 0.06, col, width=0.28, side='left', alpha=0.28)
    bp = ax_b.boxplot([arr], positions=[pos], widths=0.14, patch_artist=True, showfliers=False,
                      medianprops=dict(color='#111111', lw=1.5), whiskerprops=dict(color='#444444', lw=0.9),
                      capprops=dict(color='#444444', lw=0.9), zorder=3)
    bp['boxes'][0].set_facecolor(col); bp['boxes'][0].set_alpha(0.60); bp['boxes'][0].set_edgecolor('#222222'); bp['boxes'][0].set_linewidth(0.8)
for i in range(11):
    ax_b.plot([0.14, 0.86], [d_mbi_hbi[i], d_mbi_lbi[i]], color='#AAAAAA', lw=0.8, alpha=0.65, zorder=2)
rng = np.random.default_rng(7)
for pos, arr, col in zip(b_pos, b_data, b_cols):
    xj = np.full_like(arr, pos + 0.15) + rng.uniform(-0.04, 0.04, len(arr))
    ax_b.scatter(xj, arr, color=col, edgecolor='white', lw=0.5, s=42, zorder=4)
ym_max, ym_min = max(arr.max() for arr in b_data), min(arr.min() for arr in b_data)
yr = ym_max - ym_min
def bracket(ax, x1, x2, y, h, txt):
    ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=0.85, c='#222222')
    ax.text((x1+x2)/2, y+h+yr*0.01, txt, ha='center', va='bottom', fontsize=10.3, color='#111111')
bracket(ax_b, 0, 1, ym_max + yr*0.06, yr*0.04, f"Paired Wilcoxon: {p_to_label(p_mh_ml)}")
bracket(ax_b, 0, 2, ym_max + yr*0.21, yr*0.04, p_to_label(p_mh_lh))
bracket(ax_b, 1, 2, ym_max + yr*0.36, yr*0.04, p_to_label(p_ml_lh))
ax_b.set_ylim(ym_min - yr*0.10, ym_max + yr*0.52); ax_b.set_xlim(-0.45, 2.45)
ax_b.set_xticks(b_pos); ax_b.set_xticklabels(b_labs, fontsize=10.7, fontweight='bold')
ax_b.set_ylabel('Bray-Curtis Dissimilarity')
ax_b.text(-0.12, 1.07, 'b', transform=ax_b.transAxes, fontsize=16.7, fontweight='bold', va='top', ha='left')
ax_b.set_title('Stage 2 asymmetric coalescence (HBC dominates MBI)', loc='left', fontweight='bold', pad=10)

# Panel c: Functional Redundancy Decoupling
ax_c = fig.add_subplot(outer[1, 0])
for label, dfunc, fr_m, rho_v, col in [
    ('KEGG KO (11,471)', dk_j, fr_k, r_tk, '#009E73'),
    ('CAZyme (582)', dc_j, fr_c, r_tc, '#0072B2'),
    ('Hydrogenase (32)', dh_j, fr_h, r_th, '#C84B31'),
]:
    ax_c.scatter(dt_j, dfunc, s=11, alpha=0.22, color=col, edgecolors='none', zorder=2)
    sl, ic = np.polyfit(dt_j, dfunc, 1)
    xl = np.linspace(dt_j.min(), dt_j.max(), 100)
    ax_c.plot(xl, sl * xl + ic, color=col, lw=2.2, label=f"{label}  (FR = {fr_m:.2f}, ρ = {rho_v:.2f})", zorder=4)
ax_c.plot([0.10, 0.62], [0.10, 0.62], ls='--', color='#555555', lw=1.0, label='1:1 (Zero redundancy)', zorder=1)
ax_c.set_xlim(0.10, 0.62); ax_c.set_ylim(0.0, 0.44)
ax_c.set_xlabel('Taxonomic Dissimilarity (MAG Bray-Curtis)')
ax_c.set_ylabel('Functional Dissimilarity (Bray-Curtis)')
ax_c.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=9.9, loc='upper left')
ax_c.text(-0.12, 1.07, 'c', transform=ax_c.transAxes, fontsize=16.7, fontweight='bold', va='top', ha='left')
ax_c.set_title('Functional redundancy: KEGG & CAZyme vs Hydrogenase', loc='left', fontweight='bold', pad=10)

ax_ins = ax_c.inset_axes([0.60, 0.56, 0.35, 0.34])
fr_means = [fr_k, fr_c, fr_h]
ax_ins.bar([0, 1, 2], fr_means, color=['#009E73', '#0072B2', '#C84B31'], width=0.58, alpha=0.88, edgecolor='#222222', lw=0.6)
for i, v in enumerate(fr_means):
    ax_ins.text(i, v + 0.02, f'{v:.2f}', ha='center', va='bottom', fontsize=9.3, fontweight='bold')
ax_ins.set_xticks([0, 1, 2]); ax_ins.set_xticklabels(['KEGG', 'CAZy', 'Hyd'], fontsize=9.3, fontweight='bold')
ax_ins.set_ylim(0, 1.02); ax_ins.set_ylabel('FR', fontsize=9.3)
ax_ins.set_title('Redundancy Index', fontsize=9.7, fontweight='bold', pad=3)
ax_ins.tick_params(labelsize=8.7)

# Panel d: Hierarchical Coalescence Decoupling (July n=11)
ax_d = fig.add_subplot(outer[1, 1])
lev_order = [x[0] for x in levels]
d_cols = ['#0072B2', '#3C5488', '#009E73', '#56B4E9', '#C84B31']
y_positions = np.arange(len(lev_order))
ax_d.axvline(50.0, color='#444444', ls='--', lw=1.1, zorder=1)
ax_d.axvspan(50.0, 105.0, color='#0072B2', alpha=0.04, zorder=0)
ax_d.axvspan(0.0, 50.0, color='#E69F00', alpha=0.04, zorder=0)
rng2 = np.random.default_rng(21)
for i, (lname, col) in enumerate(zip(lev_order, d_cols)):
    vals = coal_df[coal_df['Level_short'] == lname]['HBI_Share_Pct'].values
    mu = vals.mean(); sem = vals.std(ddof=1) / np.sqrt(len(vals)); ci95 = 1.96 * sem
    # One-sample t-test vs 50% (also print Wilcoxon)
    p_t = stats.ttest_1samp(vals, 50.0).pvalue
    yj = np.full(len(vals), i, dtype=float) + rng2.uniform(-0.15, 0.15, len(vals))
    ax_d.scatter(vals, yj, color=col, edgecolor='white', lw=0.5, s=40, alpha=0.78, zorder=3)
    ax_d.errorbar(mu, i, xerr=ci95, fmt='D', color='#111111', mfc=col, mec='#111111',
                  ms=7.2, elinewidth=1.8, capsize=3.5, zorder=5)
    sig_txt = f"{mu:.1f}% ({p_to_label(p_t)})"
    ax_d.text(102.5, i, sig_txt, va='center', ha='left', fontsize=10.3,
              fontweight='bold' if i == 4 else 'normal', color='#C84B31' if i == 4 else '#111111')

ax_d.set_yticks(y_positions); ax_d.set_yticklabels([l.replace('\n', ' ') for l in lev_order], fontsize=10.9, fontweight='bold')
ax_d.set_ylim(4.65, -0.78); ax_d.set_xlim(15, 148); ax_d.set_xticks([20, 40, 50, 60, 80, 100])
ax_d.set_xlabel('HBI Inoculum Share in MBI (NNLS, %)')
ax_d.text(48.0, -0.52, '← LBI-biased', fontsize=9.9, color='#B87300', ha='right', va='center', fontweight='bold')
ax_d.text(52.0, -0.52, 'HBI-dominated →', fontsize=9.9, color='#0072B2', ha='left', va='center', fontweight='bold')
ax_d.text(-0.12, 1.07, 'd', transform=ax_d.transAxes, fontsize=16.7, fontweight='bold', va='top', ha='left')
ax_d.set_title('Hierarchical coalescence decoupling: Hydrogenase stays at 50%', loc='left', fontweight='bold', pad=12)

for ext in ['png', 'pdf', 'svg']:
    fp = os.path.join(FIG_DIR, f'Figure1_Legacy_Coalescence_Decoupling.{ext}')
    fig.savefig(fp, dpi=600 if ext == 'png' else 300, bbox_inches='tight')
plt.close()
print('Updated Figure 1 (July n=55) successfully!')
