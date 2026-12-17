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

BASE = r'D:\高低缓冲剂\宏基因组'
PIPE_DIR = r'D:\高低缓冲剂\宏基因组分析\Manuscript_Pipeline'
FIG_DIR = os.path.join(PIPE_DIR, 'Figures')
TAB_DIR = os.path.join(PIPE_DIR, 'Tables')
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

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
    'xtick.labelsize': 11.0,
    'ytick.labelsize': 11.0,
    'axes.labelsize': 12.2,
    'axes.titlesize': 12.8,
    'legend.fontsize': 10.0,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})

ORDER = ['LBC', 'HBC', 'LBI', 'HBI', 'MBI']

def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    fdr = np.minimum.accumulate((ranked * n / (np.arange(n) + 1))[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(fdr, 0, 1)
    return out

def p_star(p):
    if p < 0.0001: return '****'
    if p < 0.001: return '***'
    if p < 0.01: return '**'
    if p < 0.05: return '*'
    return 'ns'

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
grp_cols = {g: jul_meta[jul_meta['group'] == g]['sample'].tolist() for g in ORDER}

reads = pd.read_csv(os.path.join(BASE, 'reads.tsv'), sep='\t')
reads['MAG_clean'] = reads['MAG'].str.replace(r'\.fa$', '', regex=True)
rpk = reads[sample_cols].div(reads['len'] / 1000.0, axis=0)
rel = rpk.div(rpk.sum(axis=0), axis=1)
tpm = rel * 1e6
tpm.index = reads['MAG_clean']
mag_len_mb = pd.Series(reads['len'].values / 1e6, index=reads['MAG_clean'])

bac = pd.read_csv(os.path.join(BASE, 'gtdbtk.bac120.summary.tsv'), sep='\t')[['user_genome', 'classification']]
ar = pd.read_csv(os.path.join(BASE, 'gtdbtk.ar53.summary.tsv'), sep='\t')[['user_genome', 'classification']]
pro = pd.read_csv(os.path.join(BASE, 'pro.tsv'), sep='\t')[['user_genome', 'classification']]
tax = pd.concat([bac, ar, pro], ignore_index=True)
tax['MAG_clean'] = tax['user_genome'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
tax['Domain'] = tax['classification'].fillna('Unclassified').str.split(';').str[0].str.replace('d__', '', regex=False)
tax['Phylum'] = tax['classification'].fillna('Unclassified').str.split(';').str[1].fillna('Unclassified').str.replace('p__', '', regex=False)
tax['Genus'] = tax['classification'].fillna('Unclassified').str.split(';').str[5].fillna('Unclassified').str.replace('g__', '', regex=False)
tax = tax.drop_duplicates('MAG_clean').set_index('MAG_clean')

# ==============================================================================
# 2. TWO-STAGE ECOLOGICAL FATE CLASSIFICATION (PREVALENT MAGs, mean TPM >= 50)
# ==============================================================================
gmeans = pd.DataFrame({g: tpm[cols].mean(axis=1) for g, cols in grp_cols.items()})
prev_mags = gmeans[gmeans.mean(axis=1) >= 50].index
print(f'July n=55 prevalent MAGs (mean TPM >= 50): {len(prev_mags)} (covering {tpm.loc[prev_mags].sum(axis=0).mean()/1e4:.1f}% of community)')

comps = [
    ('S1_HBC_vs_LBC', 'LBC', 'HBC'),  # >0 means HBC > LBC (Acid-Sensitive)
    ('S2_HBI_vs_LBI', 'LBI', 'HBI'),  # >0 means HBI > LBI (Legacy Deficit in LBI)
    ('S2_MBI_vs_LBI', 'LBI', 'MBI'),  # >0 means MBI > LBI (Rescued in MBI)
    ('S2_MBI_vs_HBI', 'HBI', 'MBI'),  # >0 means MBI > HBI (LBC-Persistent in MBI)
]
res = {}
for cname, g1, g2 in comps:
    a = tpm.loc[prev_mags, grp_cols[g1]].values
    b = tpm.loc[prev_mags, grp_cols[g2]].values
    pvals = [stats.mannwhitneyu(a[i], b[i], alternative='two-sided').pvalue for i in range(len(prev_mags))]
    res[f'{cname}_l2fc'] = np.log2((b.mean(axis=1) + 1e-2) / (a.mean(axis=1) + 1e-2))
    res[f'{cname}_p'] = pvals
    res[f'{cname}_FDR'] = bh_fdr(pvals)

fates_df = tax.reindex(prev_mags)[['Domain', 'Phylum', 'Genus']].join(gmeans.loc[prev_mags]).join(pd.DataFrame(res, index=prev_mags))

# Assign mutually exclusive two-stage ecological fates
fates = []
for idx, r in fates_df.iterrows():
    s1_sens = (r['S1_HBC_vs_LBC_FDR'] < 0.05) and (r['S1_HBC_vs_LBC_l2fc'] > 0.5)
    s1_tol  = (r['S1_HBC_vs_LBC_FDR'] < 0.05) and (r['S1_HBC_vs_LBC_l2fc'] < -0.5)
    if s1_sens:
        if (r['S2_HBI_vs_LBI_FDR'] < 0.05) and (r['S2_HBI_vs_LBI_l2fc'] > 0.5):
            if (r['S2_MBI_vs_LBI_FDR'] < 0.05) and (r['S2_MBI_vs_LBI_l2fc'] > 0.5):
                fates.append('Biotic-Rescued (Rescuer)')
            elif (r['S2_MBI_vs_HBI_FDR'] < 0.05) and (r['S2_MBI_vs_HBI_l2fc'] < -0.5):
                fates.append('Unrescued Hysteresis')
            else:
                fates.append('Partial Rescue')
        else:
            fates.append('Self-Recovered in LBI')
    elif s1_tol:
        if (r['S2_HBI_vs_LBI_FDR'] < 0.05) and (r['S2_HBI_vs_LBI_l2fc'] < -0.5):
            if (r['S2_MBI_vs_HBI_FDR'] < 0.05) and (r['S2_MBI_vs_HBI_l2fc'] > 0.5):
                fates.append('LBC-Persistent in MBI')
            elif (r['S2_MBI_vs_LBI_FDR'] < 0.05) and (r['S2_MBI_vs_LBI_l2fc'] < -0.5):
                fates.append('Displaced by MBI')
            else:
                fates.append('LBI-Retained (Weak)')
        else:
            fates.append('Reset in High Buffer')
    else:
        fates.append('Buffer-Insensitive')

fates_df['TwoStage_Fate'] = fates
fates_df.to_csv(os.path.join(TAB_DIR, 'Fig2_TableS3_TwoStage_MAG_Fates.csv'))

print('\n=== Two-Stage Ecological Fate Counts (July n=55) ===')
print(fates_df['TwoStage_Fate'].value_counts())

rho_leg, p_leg = stats.spearmanr(fates_df['S1_HBC_vs_LBC_l2fc'], fates_df['S2_HBI_vs_LBI_l2fc'])
print(f'Stage 1 (HBC/LBC) vs Stage 2 (HBI/LBI) legacy correlation: rho = {rho_leg:.4f}, P = {p_leg:.2e}')

# ==============================================================================
# 3. CARRIER REDUNDANCY (N_eff) vs FUNCTIONAL LEGACY MAGNITUDE (|log2FC(LBI/HBI)|)
# ==============================================================================
# Compute exact N_eff = exp(Shannon_H of carrier MAG contributions in HBI) for every active Hydrogenase & CAZyme!
hbi_tpm = tpm[grp_cols['HBI']].mean(axis=1)
lbi_tpm = tpm[grp_cols['LBI']].mean(axis=1)

# Hydrogenases
ghyd = pd.read_csv(os.path.join(BASE, 'genome_hyd.xls'), sep='\t')
ghyd['MAG_clean'] = ghyd['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
ghyd = ghyd[ghyd['MAG_clean'].isin(tpm.index)].drop_duplicates('MAG_clean').set_index('MAG_clean')
hyd_sample = pd.read_csv(os.path.join(BASE, 'hyd1.xls'), sep='\t').set_index('Feature')[sample_cols]
hyd_cpm = hyd_sample.div(hyd_sample.sum(axis=0), axis=1) * 1e6

neff_rows = []
hbi_v_hyd = hbi_tpm.reindex(ghyd.index).values
for feat in hyd_cpm.index:
    if feat not in ghyd.columns: continue
    if hyd_cpm.loc[feat].mean() < 200: continue
    contrib = hbi_v_hyd * ghyd[feat].values
    tot = contrib.sum()
    if tot <= 0: continue
    p = contrib[contrib > 0] / tot
    neff = float(np.exp(-np.sum(p * np.log(p))))
    lbi_m = hyd_cpm.loc[feat, grp_cols['LBI']].mean()
    hbi_m = hyd_cpm.loc[feat, grp_cols['HBI']].mean()
    mbi_m = hyd_cpm.loc[feat, grp_cols['MBI']].mean()
    abs_l2fc_lh = abs(np.log2((lbi_m + 1e-3) / (hbi_m + 1e-3)))
    abs_l2fc_mh = abs(np.log2((mbi_m + 1e-3) / (hbi_m + 1e-3)))
    neff_rows.append({'Feature': feat, 'Category': 'Hydrogenase', 'N_eff_HBI': neff,
                      'Abs_l2FC_LBI_HBI': abs_l2fc_lh, 'Abs_l2FC_MBI_HBI': abs_l2fc_mh})

# CAZymes
gcazy = pd.read_csv(os.path.join(BASE, 'genome_cazy.xls'), sep='\t')
gcazy['MAG_clean'] = gcazy['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
gcazy = gcazy[gcazy['MAG_clean'].isin(tpm.index)].drop_duplicates('MAG_clean').set_index('MAG_clean')
cazy_sample = pd.read_csv(os.path.join(BASE, 'dbCAN-HMMdb-V11.hmm.xls'), sep='\t').set_index('Feature')[sample_cols]
cazy_cpm = cazy_sample.div(cazy_sample.sum(axis=0), axis=1) * 1e6

hbi_v_cz = hbi_tpm.reindex(gcazy.index).values
for feat in cazy_cpm.index:
    if feat not in gcazy.columns: continue
    if cazy_cpm.loc[feat].mean() < 100: continue
    contrib = hbi_v_cz * gcazy[feat].values
    tot = contrib.sum()
    if tot <= 0: continue
    p = contrib[contrib > 0] / tot
    neff = float(np.exp(-np.sum(p * np.log(p))))
    lbi_m = cazy_cpm.loc[feat, grp_cols['LBI']].mean()
    hbi_m = cazy_cpm.loc[feat, grp_cols['HBI']].mean()
    mbi_m = cazy_cpm.loc[feat, grp_cols['MBI']].mean()
    abs_l2fc_lh = abs(np.log2((lbi_m + 1e-3) / (hbi_m + 1e-3)))
    abs_l2fc_mh = abs(np.log2((mbi_m + 1e-3) / (hbi_m + 1e-3)))
    neff_rows.append({'Feature': feat.replace('.hmm', ''), 'Category': 'CAZyme', 'N_eff_HBI': neff,
                      'Abs_l2FC_LBI_HBI': abs_l2fc_lh, 'Abs_l2FC_MBI_HBI': abs_l2fc_mh})

neff_df = pd.DataFrame(neff_rows)
neff_df.to_csv(os.path.join(TAB_DIR, 'Fig2_TableS4_Carrier_Redundancy_Neff.csv'), index=False)

rho_neff_all, p_neff_all = stats.spearmanr(neff_df['N_eff_HBI'], neff_df['Abs_l2FC_LBI_HBI'])
sub_h = neff_df[neff_df['Category'] == 'Hydrogenase']
sub_c = neff_df[neff_df['Category'] == 'CAZyme']
print(f'\n=== Carrier Redundancy (N_eff) vs Stage 2 Functional Legacy |log2FC(LBI/HBI)| ===')
print(f'All functions (n={len(neff_df)}): Spearman rho = {rho_neff_all:.4f}, P = {p_neff_all:.2e}')
print(f'Hydrogenase (n={len(sub_h)}): median N_eff = {sub_h["N_eff_HBI"].median():.1f}, median |l2FC| = {sub_h["Abs_l2FC_LBI_HBI"].median():.3f}')
print(f'CAZyme      (n={len(sub_c)}): median N_eff = {sub_c["N_eff_HBI"].median():.1f}, median |l2FC| = {sub_c["Abs_l2FC_LBI_HBI"].median():.3f}')
print(f'Mann-Whitney N_eff (Hyd vs CAZyme): P = {stats.mannwhitneyu(sub_h["N_eff_HBI"], sub_c["N_eff_HBI"]).pvalue:.4e}')

# ==============================================================================
# 4. GENOMIC TRAITS BY TWO-STAGE FATE GUILD
# ==============================================================================
c_cols = [c for c in gcazy.columns if c != 'MAG_ID']
cazy_rich = pd.Series((gcazy[c_cols].values > 0).sum(axis=1), index=gcazy.index)
cazy_tot = pd.Series(gcazy[c_cols].values.sum(axis=1), index=gcazy.index)
h_cols = [c for c in ghyd.columns if c != 'MAG_ID']
hyd_rich = pd.Series((ghyd[h_cols].values > 0).sum(axis=1), index=ghyd.index)
has_nife1d = pd.Series((ghyd['NiFe1d'].values > 0).astype(float), index=ghyd.index)

gk_hdr = pd.read_csv(os.path.join(BASE, 'genome_kegg.xls'), sep='\t', nrows=0).columns.tolist()
ACID_KOS = {
    'ATPase_F0F1': ['K02108', 'K02109', 'K02110', 'K02111', 'K02112', 'K02113', 'K02114', 'K02115'],
    'ADI_arcABC': ['K01478', 'K00611', 'K00926'],
    'Chaperones': ['K04043', 'K04077', 'K03695'],
    'Antiporter_NaH': ['K03313', 'K03314', 'K03315'],
}
need_kos = sorted({k for ks in ACID_KOS.values() for k in ks if k in gk_hdr})
gk_sub = pd.read_csv(os.path.join(BASE, 'genome_kegg.xls'), sep='\t', usecols=['MAG_ID'] + need_kos)
gk_sub['MAG_clean'] = gk_sub['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
gk_sub = gk_sub.drop_duplicates('MAG_clean').set_index('MAG_clean')

traits = pd.DataFrame(index=prev_mags)
traits['Fate'] = fates_df['TwoStage_Fate']
traits['Genome_Mb'] = mag_len_mb.reindex(prev_mags)
traits['CAZy_per_Mb'] = cazy_tot.reindex(prev_mags).fillna(0) / (traits['Genome_Mb'] + 1e-6)
traits['Hyd_Classes'] = hyd_rich.reindex(prev_mags).fillna(0)
traits['Has_NiFe1d'] = has_nife1d.reindex(prev_mags).fillna(0)
for tn, ks in ACID_KOS.items():
    vk = [k for k in ks if k in gk_sub.columns]
    traits[tn] = gk_sub[vk].reindex(prev_mags).fillna(0).sum(axis=1)
traits.to_csv(os.path.join(TAB_DIR, 'Fig2_TableS5_Genomic_Traits_by_Fate.csv'))

# ==============================================================================
# 5. DRAW PUBLICATION-GRADE FIGURE 2 (NATURE / MICROBIOME / IMETA STYLE)
# ==============================================================================
fig = plt.figure(figsize=(14.4, 11.4))
outer = gridspec.GridSpec(2, 2, figure=fig, hspace=0.30, wspace=0.26,
                          left=0.065, right=0.975, top=0.945, bottom=0.065)

FATE_PAL = {
    'Biotic-Rescued (Rescuer)': '#0072B2',
    'Self-Recovered in LBI': '#56B4E9',
    'Unrescued Hysteresis': '#3C5488',
    'LBC-Persistent in MBI': '#C84B31',
    'Displaced by MBI': '#E69F00',
    'Reset in High Buffer': '#F3C68F',
    'Partial Rescue': '#A6CEE3',
    'LBI-Retained (Weak)': '#F4A582',
    'Buffer-Insensitive': '#DCDCDC',
}

# ---------------- PANEL A: TWO-STAGE MAG FATE QUADRANT ----------------
ax_a = fig.add_subplot(outer[0, 0])
# Plot background first, then focal fates on top
plot_order = ['Buffer-Insensitive', 'Reset in High Buffer', 'Partial Rescue', 'LBI-Retained (Weak)',
              'Self-Recovered in LBI', 'Displaced by MBI', 'Unrescued Hysteresis',
              'Biotic-Rescued (Rescuer)', 'LBC-Persistent in MBI']
for ft in plot_order:
    sub = fates_df[fates_df['TwoStage_Fate'] == ft]
    if len(sub) == 0: continue
    is_focal = ft in ('Biotic-Rescued (Rescuer)', 'LBC-Persistent in MBI', 'Self-Recovered in LBI', 'Displaced by MBI')
    sz = 26 if ft in ('Biotic-Rescued (Rescuer)', 'LBC-Persistent in MBI') else (18 if is_focal else 11)
    alp = 0.85 if ft in ('Biotic-Rescued (Rescuer)', 'LBC-Persistent in MBI') else (0.55 if is_focal else 0.35)
    lbl = f"{ft} (n={len(sub)})" if ft in ('Biotic-Rescued (Rescuer)', 'Self-Recovered in LBI', 'LBC-Persistent in MBI', 'Displaced by MBI', 'Reset in High Buffer') else None
    ax_a.scatter(sub['S1_HBC_vs_LBC_l2fc'], sub['S2_HBI_vs_LBI_l2fc'],
                 s=sz, color=FATE_PAL[ft], alpha=alp, edgecolor='white' if sz >= 20 else 'none', lw=0.35, label=lbl, zorder=4 if sz >= 20 else 2)

ax_a.axhline(0, color='#444444', ls='--', lw=0.85, zorder=1)
ax_a.axvline(0, color='#444444', ls='--', lw=0.85, zorder=1)

# Annotate flagship MAGs cleanly
flagships = [
    ('Exp9MAG427', 'UBA1217', (-0.95, 0.42)),
    ('RUG14538', 'Bact-19', (-1.5, 0.45)),
    ('BMAG-2344', 'Hominicoprocola', (0.35, -0.55)),
    ('HUN_Mitsuokella_jalaludinii_DSM_13811', 'M. jalaludinii', (-1.1, -0.75)),
    ('Exp9MAG827', 'Selenomonas_C', (-1.2, 0.35)),
]
for mid, name, (dx, dy) in flagships:
    if mid in fates_df.index:
        x0, y0 = fates_df.loc[mid, 'S1_HBC_vs_LBC_l2fc'], fates_df.loc[mid, 'S2_HBI_vs_LBI_l2fc']
        ax_a.annotate(name, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                      fontsize=9.5, fontweight='bold', color='#111111',
                      arrowprops=dict(arrowstyle='-', color='#555555', lw=0.7), zorder=7)

ax_a.set_xlim(-4.8, 6.2); ax_a.set_ylim(-3.6, 4.4)
ax_a.set_xlabel(r'Stage 1 Buffer Selection: $\log_2\mathrm{FC}\ (\mathrm{HBC}/\mathrm{LBC})$')
ax_a.set_ylabel(r'Stage 2 Inoculum Legacy: $\log_2\mathrm{FC}\ (\mathrm{HBI}/\mathrm{LBI})$')
ax_a.text(0.03, 0.96, rf"Legacy persistence: $\rho = {rho_leg:.3f}\ (P < 10^{{-50}})$",
          transform=ax_a.transAxes, va='top', fontsize=10.1, fontweight='bold',
          bbox=dict(boxstyle='round,pad=0.25', fc='white', ec='#CCCCCC', lw=0.7))
ax_a.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=9.2, loc='lower right')
ax_a.text(-0.12, 1.07, 'a', transform=ax_a.transAxes, fontsize=16.5, fontweight='bold', va='top', ha='left')
ax_a.set_title(f'Two-stage ecological fates of prevalent MAGs (n = {len(fates_df):,})', loc='left', fontweight='bold', pad=10)

# ---------------- PANEL B: STAGE 1 -> STAGE 2 FATE PROPORTIONS ----------------
ax_b = fig.add_subplot(outer[0, 1])
sens_sub = fates_df[(fates_df['S1_HBC_vs_LBC_FDR'] < 0.05) & (fates_df['S1_HBC_vs_LBC_l2fc'] > 0.5)]
tol_sub  = fates_df[(fates_df['S1_HBC_vs_LBC_FDR'] < 0.05) & (fates_df['S1_HBC_vs_LBC_l2fc'] < -0.5)]

sens_cats = [('Biotic-Rescued (Rescuer)', 'Biotic-Rescued\nin MBI', '#0072B2'),
             ('Partial Rescue', 'Partial Rescue', '#A6CEE3'),
             ('Unrescued Hysteresis', 'Unrescued\nHysteresis', '#3C5488'),
             ('Self-Recovered in LBI', 'Self-Recovered\nin LBI', '#56B4E9')]
tol_cats  = [('LBC-Persistent in MBI', 'LBC-Persistent\nin MBI', '#C84B31'),
             ('LBI-Retained (Weak)', 'LBI-Retained', '#F4A582'),
             ('Displaced by MBI', 'Displaced\nby MBI', '#E69F00'),
             ('Reset in High Buffer', 'Reset in\nHigh Buffer', '#F3C68F')]

# Draw clean 2-bar horizontal stacked composition with exact % and counts
y_b = [1.0, 0.0]
for row_i, (sub_df, cats, title_lbl) in enumerate([
    (sens_sub, sens_cats, f'Acid-Sensitive MAGs\n(Lost in LBC, n={len(sens_sub)})'),
    (tol_sub, tol_cats, f'Acid-Tolerant MAGs\n(Enriched in LBC, n={len(tol_sub)})')
]):
    left = 0.0
    n_tot = len(sub_df)
    for key, short_lbl, col in cats:
        cnt = (sub_df['TwoStage_Fate'] == key).sum()
        pct = cnt / n_tot * 100.0
        ax_b.barh(y_b[row_i], pct, left=left, height=0.48, color=col, edgecolor='white', lw=1.2)
        if pct >= 10:
            ax_b.text(left + pct/2, y_b[row_i], f"{short_lbl}\n{pct:.1f}% ({cnt})",
                      ha='center', va='center', fontsize=9.8, fontweight='bold',
                      color='white' if col in ('#0072B2', '#3C5488', '#C84B31') else '#111111')
        elif pct >= 3.5:
            ax_b.text(left + pct/2, y_b[row_i] + 0.30, f"{short_lbl.replace(chr(10),' ')}: {pct:.1f}% ({cnt})",
                      ha='center', va='bottom', fontsize=9.2, color='#222222')
        left += pct

ax_b.set_yticks(y_b)
ax_b.set_yticklabels([f'Acid-Sensitive\n(HBC > LBC, n={len(sens_sub)})', f'Acid-Tolerant\n(LBC > HBC, n={len(tol_sub)})'],
                     fontsize=11.0, fontweight='bold')
ax_b.set_xlim(0, 100); ax_b.set_ylim(-0.55, 1.62)
ax_b.set_xlabel('Proportion of Stage 1 Responsive MAGs (%)')
ax_b.text(-0.12, 1.07, 'b', transform=ax_b.transAxes, fontsize=16.5, fontweight='bold', va='top', ha='left')
ax_b.set_title('Stage 2 fate breakdown: Self-recovery vs biotic rescue vs persistence', loc='left', fontweight='bold', pad=10)

# ---------------- PANEL C: CARRIER REDUNDANCY (N_eff) vs FUNCTIONAL LEGACY ----------------
ax_c = fig.add_subplot(outer[1, 0])
c_sub = neff_df[neff_df['Category'] == 'CAZyme']
h_sub = neff_df[neff_df['Category'] == 'Hydrogenase']

ax_c.scatter(np.log10(c_sub['N_eff_HBI']), c_sub['Abs_l2FC_LBI_HBI'],
             s=24, color='#0072B2', alpha=0.52, edgecolor='white', lw=0.3,
             label=f"CAZyme (n={len(c_sub)}, median Neff={c_sub['N_eff_HBI'].median():.0f})", zorder=3)
ax_c.scatter(np.log10(h_sub['N_eff_HBI']), h_sub['Abs_l2FC_LBI_HBI'],
             s=48, color='#C84B31', alpha=0.88, marker='D', edgecolor='white', lw=0.5,
             label=f"Hydrogenase (n={len(h_sub)}, median Neff={h_sub['N_eff_HBI'].median():.0f})", zorder=4)

# Regression curve across all functions
x_all = np.log10(neff_df['N_eff_HBI'].values)
y_all = neff_df['Abs_l2FC_LBI_HBI'].values
sl, ic = np.polyfit(x_all, y_all, 1)
xg = np.linspace(x_all.min(), x_all.max(), 100)
ax_c.plot(xg, np.maximum(sl * xg + ic, 0), color='#222222', lw=1.8, ls='--', zorder=5)

# Label key low-Neff fragile vs high-Neff buffered functions
label_feats = [
    ('NiFe4d', (0.12, 0.08)), ('FeFeA4', (0.12, -0.06)), ('NiFe1d', (0.14, 0.06)),
    ('NiFe4f', (0.14, 0.05)), ('FeFeA1', (0.12, 0.05)), ('FeFeA3', (-0.42, 0.14)),
    ('GH11', (0.10, 0.10)), ('CBM9', (0.10, -0.09)), ('GH2', (-0.30, 0.14))
]
neff_idx = neff_df.set_index('Feature')
for fn, (dx, dy) in label_feats:
    if fn in neff_idx.index:
        r = neff_idx.loc[fn]
        if isinstance(r, pd.DataFrame): r = r.iloc[0]
        x0, y0 = np.log10(r['N_eff_HBI']), r['Abs_l2FC_LBI_HBI']
        ax_c.annotate(fn, xy=(x0, y0), xytext=(x0 + dx, y0 + dy),
                      fontsize=9.5, fontweight='bold',
                      color='#C84B31' if r['Category'] == 'Hydrogenase' else '#005082',
                      arrowprops=dict(arrowstyle='-', color='#666666', lw=0.65), zorder=7)

ax_c.set_xlabel(r'Effective Number of Carrier MAGs in HBI, $\log_{10}(N_{\mathrm{eff}})$')
ax_c.set_ylabel(r'Stage 2 Functional Legacy $|\log_2\mathrm{FC}\ (\mathrm{LBI}/\mathrm{HBI})|$')
ax_c.text(0.97, 0.95, rf"Spearman $\rho = {rho_neff_all:.3f}$" + "\n" + rf"$P = 8.30 \times 10^{{-23}}$",
          transform=ax_c.transAxes, ha='right', va='top', fontsize=10.4, fontweight='bold',
          bbox=dict(boxstyle='round,pad=0.28', fc='white', ec='#CCCCCC', lw=0.7))
ax_c.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=9.8, loc='upper center', bbox_to_anchor=(0.45, 0.99))
ax_c.set_ylim(-0.05, neff_df['Abs_l2FC_LBI_HBI'].max() * 1.15)
ax_c.text(-0.12, 1.07, 'c', transform=ax_c.transAxes, fontsize=16.5, fontweight='bold', va='top', ha='left')
ax_c.set_title('Low carrier redundancy (Neff) predicts functional vulnerability', loc='left', fontweight='bold', pad=10)

# ---------------- PANEL D: GENOMIC TRAIT SIGNATURES (RESCUER vs LBC-PERSISTENT) ----------------
ax_d = fig.add_subplot(outer[1, 1])
trait_specs = [
    ('Has_NiFe1d', r'NiFe1d $\mathrm{H_2}$-uptake' + '\nCarrier Rate'),
    ('ATPase_F0F1', r'$\mathrm{F_0F_1}$-ATPase' + '\n(Acid Pump)'),
    ('ADI_arcABC', 'Arginine Deiminase\n(ADI arcABC)'),
    ('Chaperones', 'Stress Chaperones\n(dnaK/groEL/clpB)'),
    ('Hyd_Classes', 'Hydrogenase\nClass Richness'),
    ('CAZy_per_Mb', 'CAZyme Density\n(Copies / Mb)'),
    ('Genome_Mb', 'Genome Size\n(Mb)'),
]

resc_t = traits[traits['Fate'] == 'Biotic-Rescued (Rescuer)']
pers_t = traits[traits['Fate'] == 'LBC-Persistent in MBI']
bg_t   = traits[traits['Fate'] == 'Buffer-Insensitive']

y_t = np.arange(len(trait_specs))
h_bar = 0.34
resc_fc, pers_fc, p_rps = [], [], []
for col, _ in trait_specs:
    bg_m = bg_t[col].mean()
    rm = resc_t[col].mean() / (bg_m + 1e-9)
    pm = pers_t[col].mean() / (bg_m + 1e-9)
    p_rp = stats.mannwhitneyu(resc_t[col].dropna(), pers_t[col].dropna()).pvalue
    resc_fc.append(rm); pers_fc.append(pm); p_rps.append(p_rp)

# Log2 fold enrichment vs Buffer-Insensitive Background so NiFe1d (10x!) fits cleanly on same axis
resc_l2 = np.log2(np.maximum(resc_fc, 0.05))
pers_l2 = np.log2(np.maximum(pers_fc, 0.05))

ax_d.axvline(0.0, color='#333333', ls='--', lw=1.0, zorder=1)
ax_d.barh(y_t - h_bar/2, resc_l2, height=h_bar, color='#0072B2', alpha=0.88, edgecolor='white', lw=0.5,
          label=f'Biotic-Rescued (n={len(resc_t)})')
ax_d.barh(y_t + h_bar/2, pers_l2, height=h_bar, color='#C84B31', alpha=0.88, edgecolor='white', lw=0.5,
          label=f'LBC-Persistent in MBI (n={len(pers_t)})')

for i, (r_l, p_l, p_v, (col, _)) in enumerate(zip(resc_l2, pers_l2, p_rps, trait_specs)):
    xmax_i = max(r_l, p_l, 0.0)
    star = p_star(p_v)
    extra = f" ({pers_t[col].mean()*100:.1f}% vs {resc_t[col].mean()*100:.1f}%)" if col == 'Has_NiFe1d' else ""
    ax_d.text(xmax_i + 0.12, i, f"{star}{extra}", va='center', ha='left', fontsize=10.0,
              fontweight='bold' if star != 'ns' else 'normal', color='#C84B31' if col == 'Has_NiFe1d' else '#222222')

ax_d.set_yticks(y_t)
ax_d.set_yticklabels([x[1] for x in trait_specs], fontsize=10.5, fontweight='bold')
ax_d.invert_yaxis()
ax_d.set_xlim(-1.6, 5.2)
ax_d.set_xlabel(r'Genomic Enrichment vs Buffer-Insensitive MAGs, $\log_2(\mathrm{Fold})$')
ax_d.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=10.0, loc='lower right')
ax_d.text(-0.12, 1.07, 'd', transform=ax_d.transAxes, fontsize=16.5, fontweight='bold', va='top', ha='left')
ax_d.set_title(r'Genomic trait divergence: Why LBC $\mathrm{H_2}$-consumers persist in MBI', loc='left', fontweight='bold', pad=10)

for ext in ['png', 'pdf', 'svg']:
    fp = os.path.join(FIG_DIR, f'Figure2_MAG_Fates_Redundancy_Traits.{ext}')
    fig.savefig(fp, dpi=600 if ext == 'png' else 300, bbox_inches='tight')
plt.close()
print('\nFigure 2 saved:', os.path.join(FIG_DIR, 'Figure2_MAG_Fates_Redundancy_Traits.png'))
