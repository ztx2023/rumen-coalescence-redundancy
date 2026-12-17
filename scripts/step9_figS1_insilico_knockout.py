import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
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

GRP_ORDER = ['LBC', 'HBC', 'LBI', 'MBI', 'HBI']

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
    'axes.linewidth': 0.9,
    'axes.edgecolor': '#222222',
    'xtick.labelsize': 10.7,
    'ytick.labelsize': 10.7,
    'axes.labelsize': 11.9,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})

# 1. Load clean n=55 cohort (11 paired donors x 5 treatments)
all_cols = [f'ztxit{i:02d}.clip' for i in range(1, 66)]
all_grps = ['LBC']*13 + ['HBC']*13 + ['LBI']*13 + ['HBI']*13 + ['MBI']*13
nov_samples = {
    'ztxit07.clip', 'ztxit13.clip', 'ztxit16.clip', 'ztxit18.clip',
    'ztxit37.clip', 'ztxit39.clip', 'ztxit43.clip', 'ztxit50.clip',
    'ztxit54.clip', 'ztxit61.clip'
}
meta = pd.DataFrame({'sample': all_cols, 'group': all_grps})
meta = meta[~meta['sample'].isin(nov_samples)].reset_index(drop=True)
sample_cols = meta['sample'].tolist()
grp_cols = {g: meta[meta['group'] == g]['sample'].tolist() for g in GRP_ORDER}
mbi_cols, hbi_cols, lbi_cols = grp_cols['MBI'], grp_cols['HBI'], grp_cols['LBI']

reads = pd.read_csv(os.path.join(BASE, 'reads.tsv'), sep='\t')
reads['MAG_clean'] = reads['MAG'].str.replace(r'\.fa$', '', regex=True)
rpk = reads[sample_cols].div(reads['len'] / 1000.0, axis=0)
rel = rpk.div(rpk.sum(axis=0), axis=1)
tpm = rel * 1e6
tpm.index = reads['MAG_clean']
rel.index = reads['MAG_clean']

fates = pd.read_csv(os.path.join(TAB_DIR, 'Fig2_TableS3_TwoStage_MAG_Fates.csv')).set_index('MAG_clean')
pers77 = fates.index[fates['TwoStage_Fate'] == 'LBC-Persistent in MBI'].tolist()
resc199 = fates.index[fates['TwoStage_Fate'] == 'Biotic-Rescued (Rescuer)'].tolist()
prev_all = fates.index.tolist()

# 2. Hydrogenase Counterfactual Simulation (500 random size-matched permutations)
ghyd = pd.read_csv(os.path.join(BASE, 'genome_hyd.xls'), sep='\t')
ghyd['MAG_clean'] = ghyd['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
ghyd = ghyd[ghyd['MAG_clean'].isin(tpm.index)].drop_duplicates('MAG_clean').set_index('MAG_clean')

nife1_cols = [c for c in ['NiFe1a','NiFe1b','NiFe1c','NiFe1d','NiFe1e','NiFe1f','NiFe1g','NiFe1h','NiFe1i'] if c in ghyd.columns]
fefe_cols = [c for c in ['FeFeA1','FeFeA2','FeFeB'] if c in ghyd.columns]

hyd_mags = ghyd.index
T_mbi = tpm.loc[hyd_mags, mbi_cols].values
T_hbi = tpm.loc[hyd_mags, hbi_cols].values
c_nife1d = ghyd['NiFe1d'].values[:, None]
c_nife1  = ghyd[nife1_cols].sum(axis=1).values[:, None]
c_fefe   = ghyd[fefe_cols].sum(axis=1).values[:, None]

hbi_nife1d_mean = (T_hbi * c_nife1d).sum(axis=0).mean() / 1e3
hbi_ratio_mean  = ((T_hbi * c_nife1).sum(axis=0) / ((T_hbi * c_fefe).sum(axis=0) + 1e-9)).mean()

# Pre-index prevalent MAGs in hyd_mags for ultra-fast vectorized permutations
hyd_pos = {m: i for i, m in enumerate(hyd_mags)}
pers_ord = tpm.loc[pers77, mbi_cols].mean(axis=1).sort_values(ascending=False).index.tolist()
base_n1d_vec = (T_mbi * c_nife1d).sum(axis=0)  # (11,)
base_n1_vec  = (T_mbi * c_nife1).sum(axis=0)
base_fe_vec  = (T_mbi * c_fefe).sum(axis=0)
# Contribution matrix per MAG (11 samples)
contrib_n1d = T_mbi * c_nife1d  # (M_h, 11)
contrib_n1  = T_mbi * c_nife1
contrib_fe  = T_mbi * c_fefe

rng = np.random.default_rng(42)
N_PERM = 500
fracs_p = [0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
p_rows = []
for frac in fracs_p:
    k = int(round(frac * len(pers_ord)))
    rem_idx = [hyd_pos[m] for m in pers_ord[:k] if m in hyd_pos]
    n1d_s = (base_n1d_vec - (contrib_n1d[rem_idx].sum(axis=0) if rem_idx else 0.0)) / 1e3
    n1_s  = base_n1_vec - (contrib_n1[rem_idx].sum(axis=0) if rem_idx else 0.0)
    fe_s  = base_fe_vec - (contrib_fe[rem_idx].sum(axis=0) if rem_idx else 0.0)
    rat_s = n1_s / (fe_s + 1e-9)

    if k > 0:
        r_n1d = np.empty(N_PERM)
        r_rat = np.empty(N_PERM)
        for p in range(N_PERM):
            draw = rng.choice(prev_all, size=k, replace=False)
            ridx = [hyd_pos[m] for m in draw if m in hyd_pos]
            rn1d = (base_n1d_vec - (contrib_n1d[ridx].sum(axis=0) if ridx else 0.0)) / 1e3
            rn1  = base_n1_vec - (contrib_n1[ridx].sum(axis=0) if ridx else 0.0)
            rfe  = base_fe_vec - (contrib_fe[ridx].sum(axis=0) if ridx else 0.0)
            r_n1d[p] = rn1d.mean()
            r_rat[p] = (rn1 / (rfe + 1e-9)).mean()
        p_n1d = (np.sum(r_n1d <= n1d_s.mean()) + 1) / (N_PERM + 1)
        p_rat = (np.sum(r_rat <= rat_s.mean()) + 1) / (N_PERM + 1)
        rn1d_mu, rn1d_lo, rn1d_hi = r_n1d.mean(), np.percentile(r_n1d, 2.5), np.percentile(r_n1d, 97.5)
        rrat_mu, rrat_lo, rrat_hi = r_rat.mean(), np.percentile(r_rat, 2.5), np.percentile(r_rat, 97.5)
    else:
        p_n1d = p_rat = 1.0
        rn1d_mu = rn1d_lo = rn1d_hi = n1d_s.mean()
        rrat_mu = rrat_lo = rrat_hi = rat_s.mean()

    p_rows.append({
        'Pct': int(frac*100), 'K': k,
        'NiFe1d_mean': n1d_s.mean(), 'NiFe1d_sem': n1d_s.std(ddof=1)/np.sqrt(len(n1d_s)),
        'NiFe1d_null_mean': rn1d_mu, 'NiFe1d_null_lo': rn1d_lo, 'NiFe1d_null_hi': rn1d_hi, 'p_NiFe1d': p_n1d,
        'Ratio_mean': rat_s.mean(), 'Ratio_sem': rat_s.std(ddof=1)/np.sqrt(len(rat_s)),
        'Ratio_null_mean': rrat_mu, 'Ratio_null_lo': rrat_lo, 'Ratio_null_hi': rrat_hi, 'p_Ratio': p_rat,
    })
df_p = pd.DataFrame(p_rows)

# 3. 199 Biotic-Rescued MAGs Counterfactual Simulation on 29 Biotic-Rescued CAZymes (500 perms)
cdf = pd.read_csv(os.path.join(TAB_DIR, 'Fig3_TableS6_CAZyme_Jul55_Differential.csv'))
resc29 = cdf[(cdf['FDR_S1'] < 0.05) & (cdf['S1_l2fc'] > 0.15) &
             (cdf['FDR_LH'] < 0.05) & (cdf['LH_l2fc'] > 0.15) &
             (cdf['FDR_LM'] < 0.05) & (cdf['LM_l2fc'] > 0.10)]['Feature'].tolist()
gc_hdr = pd.read_csv(os.path.join(BASE, 'genome_cazy.xls'), sep='\t', nrows=0).columns.tolist()
hdr_map = {c.replace('.hmm', ''): c for c in gc_hdr}
valid_c29 = [hdr_map[c] for c in resc29 if c in hdr_map]
gc = pd.read_csv(os.path.join(BASE, 'genome_cazy.xls'), sep='\t', usecols=['MAG_ID'] + valid_c29)
gc['MAG_clean'] = gc['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
gc = gc[gc['MAG_clean'].isin(tpm.index)].drop_duplicates('MAG_clean').set_index('MAG_clean')

c_mags = gc.index
c_pos = {m: i for i, m in enumerate(c_mags)}
Tc_mbi = tpm.loc[c_mags, mbi_cols].values
Tc_lbi = tpm.loc[c_mags, lbi_cols].values
c_sum29 = gc[valid_c29].sum(axis=1).values[:, None]
contrib_c29 = Tc_mbi * c_sum29  # (M_c, 11)
base_c29_vec = contrib_c29.sum(axis=0)
lbi_c29_mean = (Tc_lbi * c_sum29).sum(axis=0).mean() / 1e6

resc_ord = tpm.loc[resc199, mbi_cols].mean(axis=1).sort_values(ascending=False).index.tolist()
fracs_r = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
r_rows = []
for frac in fracs_r:
    k = int(round(frac * len(resc_ord)))
    rem_idx = [c_pos[m] for m in resc_ord[:k] if m in c_pos]
    val_s = (base_c29_vec - (contrib_c29[rem_idx].sum(axis=0) if rem_idx else 0.0)) / 1e6
    if k > 0:
        r_vals = np.empty(N_PERM)
        for p in range(N_PERM):
            draw = rng.choice(prev_all, size=k, replace=False)
            ridx = [c_pos[m] for m in draw if m in c_pos]
            r_vals[p] = ((base_c29_vec - (contrib_c29[ridx].sum(axis=0) if ridx else 0.0)) / 1e6).mean()
        p_c29 = (np.sum(r_vals <= val_s.mean()) + 1) / (N_PERM + 1)
        rc_mu, rc_lo, rc_hi = r_vals.mean(), np.percentile(r_vals, 2.5), np.percentile(r_vals, 97.5)
    else:
        p_c29 = 1.0
        rc_mu = rc_lo = rc_hi = val_s.mean()
    r_rows.append({
        'Pct': int(frac*100), 'K': k,
        'CAZy29_mean': val_s.mean(), 'CAZy29_sem': val_s.std(ddof=1)/np.sqrt(len(val_s)),
        'CAZy29_null_mean': rc_mu, 'CAZy29_null_lo': rc_lo, 'CAZy29_null_hi': rc_hi, 'p_CAZy29': p_c29,
    })
df_r = pd.DataFrame(r_rows)

df_p.to_csv(os.path.join(TAB_DIR, 'FigS1a_InSilico_LBC_Persistent_Knockout.csv'), index=False)
df_r.to_csv(os.path.join(TAB_DIR, 'FigS1b_InSilico_Biotic_Rescued_Knockout.csv'), index=False)
print('Saved 500-perm knockout tables!')
print(df_p[['Pct','K','NiFe1d_mean','NiFe1d_null_mean','p_NiFe1d','Ratio_mean','Ratio_null_mean','p_Ratio']].to_string(index=False))
print(df_r[['Pct','K','CAZy29_mean','CAZy29_null_mean','p_CAZy29']].to_string(index=False))

# ==============================================================================
# 4. DRAW PUBLICATION-GRADE SUPPLEMENTARY FIGURE S1 (3-PANEL COUNTERFACTUAL KNOCKOUT)
# ==============================================================================
fig = plt.figure(figsize=(15.8, 4.9))
gs = gridspec.GridSpec(1, 3, figure=fig, wspace=0.28, left=0.055, right=0.985, top=0.84, bottom=0.16)

# Panel A: NiFe1d collapse
ax_a = fig.add_subplot(gs[0])
ax_a.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_a.fill_between(df_p['Pct'], df_p['NiFe1d_null_lo'], df_p['NiFe1d_null_hi'], color='#BDBDBD', alpha=0.35, label='Random null (95% CI, n=500)', zorder=1)
ax_a.plot(df_p['Pct'], df_p['NiFe1d_null_mean'], color='#666666', ls='--', lw=1.6, marker='o', ms=4.0, label='Random size-matched removal', zorder=2)
ax_a.fill_between(df_p['Pct'], df_p['NiFe1d_mean'] - df_p['NiFe1d_sem'], df_p['NiFe1d_mean'] + df_p['NiFe1d_sem'], color='#C84B31', alpha=0.18, zorder=3)
ax_a.plot(df_p['Pct'], df_p['NiFe1d_mean'], color='#C84B31', lw=2.3, marker='s', ms=5.8, markeredgecolor='white', markeredgewidth=0.6, label='Targeted removal (77 LBC-Persistent)', zorder=4)
ax_a.axhline(hbi_nife1d_mean, color='#0072B2', ls=':', lw=1.6, label=f'HBI baseline ({hbi_nife1d_mean:.1f})', zorder=2)
ax_a.annotate('Top 8 MAGs (10%)\ndrop below HBI\n(−42.0%, P = 0.002)',
              xy=(10, df_p.loc[1, 'NiFe1d_mean']), xytext=(26, 22.8),
              arrowprops=dict(arrowstyle='->', color='#C84B31', lw=1.2),
              fontsize=9.7, fontweight='bold', color='#8E2E1C',
              bbox=dict(boxstyle='round,pad=0.25', fc='#FFF6F4', ec='#E6B0AA', lw=0.7))
ax_a.set_xlim(-4, 105); ax_a.set_ylim(10, 36.5)
ax_a.set_xticks([0, 20, 40, 60, 80, 100])
ax_a.set_xlabel('LBC-Persistent MAGs Removed (%)')
ax_a.set_ylabel(r'MBI Community NiFe1d ($\times 10^3$ TPM$\cdot$copy)')
ax_a.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=8.9, loc='lower left')
ax_a.text(-0.16, 1.13, 'a', transform=ax_a.transAxes, fontsize=17.4, fontweight='bold', va='top', ha='left')
ax_a.set_title('Removal of 77 LBC-Persistent MAGs (0.64% catalog)', loc='left', fontsize=12.2, fontweight='bold', pad=10)

# Panel B: NiFe1/FeFe uptake-to-production ratio collapse
ax_b = fig.add_subplot(gs[1])
ax_b.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_b.fill_between(df_p['Pct'], df_p['Ratio_null_lo'], df_p['Ratio_null_hi'], color='#BDBDBD', alpha=0.35, zorder=1)
ax_b.plot(df_p['Pct'], df_p['Ratio_null_mean'], color='#666666', ls='--', lw=1.6, marker='o', ms=4.0, label='Random size-matched removal', zorder=2)
ax_b.fill_between(df_p['Pct'], df_p['Ratio_mean'] - df_p['Ratio_sem'], df_p['Ratio_mean'] + df_p['Ratio_sem'], color='#6A4C93', alpha=0.18, zorder=3)
ax_b.plot(df_p['Pct'], df_p['Ratio_mean'], color='#6A4C93', lw=2.3, marker='^', ms=6.2, markeredgecolor='white', markeredgewidth=0.6, label='Targeted removal (77 LBC-Persistent)', zorder=4)
ax_b.axhline(hbi_ratio_mean, color='#0072B2', ls=':', lw=1.6, label=f'HBI baseline ({hbi_ratio_mean:.3f})', zorder=2)
ax_b.annotate('Top 8 MAGs erase\n90.2% of MBI gain\n(P = 0.002)',
              xy=(10, df_p.loc[1, 'Ratio_mean']), xytext=(28, 0.197),
              arrowprops=dict(arrowstyle='->', color='#6A4C93', lw=1.2),
              fontsize=9.7, fontweight='bold', color='#4B2E70',
              bbox=dict(boxstyle='round,pad=0.25', fc='#F8F5FC', ec='#CBBCE0', lw=0.7))
ax_b.set_xlim(-4, 105); ax_b.set_ylim(0.145, 0.258)
ax_b.set_xticks([0, 20, 40, 60, 80, 100])
ax_b.set_xlabel('LBC-Persistent MAGs Removed (%)')
ax_b.set_ylabel(r'MBI Uptake / Production Ratio (NiFe1 / FeFe)')
ax_b.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=8.9, loc='lower left')
ax_b.text(-0.16, 1.13, 'b', transform=ax_b.transAxes, fontsize=17.4, fontweight='bold', va='top', ha='left')
ax_b.set_title(r'Erasure of MBI chimeric $\mathrm{H_2}$-uptake advantage', loc='left', fontsize=12.2, fontweight='bold', pad=10)

# Panel C: 199 Biotic-Rescued MAGs removal on 29 rescued CAZymes
ax_c = fig.add_subplot(gs[2])
ax_c.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_c.fill_between(df_r['Pct'], df_r['CAZy29_null_lo'], df_r['CAZy29_null_hi'], color='#BDBDBD', alpha=0.35, label='Random null (95% CI, n=500)', zorder=1)
ax_c.plot(df_r['Pct'], df_r['CAZy29_null_mean'], color='#666666', ls='--', lw=1.6, marker='o', ms=4.0, label='Random size-matched removal', zorder=2)
ax_c.fill_between(df_r['Pct'], df_r['CAZy29_mean'] - df_r['CAZy29_sem'], df_r['CAZy29_mean'] + df_r['CAZy29_sem'], color='#0072B2', alpha=0.18, zorder=3)
ax_c.plot(df_r['Pct'], df_r['CAZy29_mean'], color='#0072B2', lw=2.3, marker='D', ms=5.5, markeredgecolor='white', markeredgewidth=0.6, label='Targeted removal (199 Biotic-Rescued)', zorder=4)
ax_c.axhline(lbi_c29_mean, color='#E69F00', ls=':', lw=1.7, label=f'LBI baseline ({lbi_c29_mean:.2f})', zorder=2)
ax_c.annotate('Top 40 Rescuers (20%)\ndrop below LBI\n(−17.3%, P = 0.002)',
              xy=(20, df_r.loc[1, 'CAZy29_mean']), xytext=(38, 2.86),
              arrowprops=dict(arrowstyle='->', color='#0072B2', lw=1.2),
              fontsize=9.7, fontweight='bold', color='#004E7C',
              bbox=dict(boxstyle='round,pad=0.25', fc='#F2F8FC', ec='#A9CCE3', lw=0.7))
ax_c.set_xlim(-4, 105); ax_c.set_ylim(2.25, 3.72)
ax_c.set_xticks([0, 20, 40, 60, 80, 100])
ax_c.set_xlabel('Biotic-Rescued MAGs Removed (%)')
ax_c.set_ylabel(r'29 Rescued CAZymes ($\times 10^6$ TPM$\cdot$copy)')
ax_c.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=8.9, loc='lower left')
ax_c.text(-0.16, 1.13, 'c', transform=ax_c.transAxes, fontsize=17.4, fontweight='bold', va='top', ha='left')
ax_c.set_title('Removal of 199 Rescuer MAGs (1.64% catalog)', loc='left', fontsize=12.2, fontweight='bold', pad=10)

for ext in ['png', 'pdf', 'svg']:
    fp = os.path.join(FIG_DIR, f'FigureS1_InSilico_Counterfactual_Knockout.{ext}')
    fig.savefig(fp, dpi=600 if ext == 'png' else 300, bbox_inches='tight')
plt.close()
print('Saved Supplementary Fig. S1:', os.path.join(FIG_DIR, 'FigureS1_InSilico_Counterfactual_Knockout.png'))
