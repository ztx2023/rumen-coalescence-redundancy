import os
import warnings
warnings.filterwarnings('ignore')

import openpyxl
import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle, Ellipse
import matplotlib.transforms as transforms

XL_PATH = r'D:\高低缓冲剂\高低缓冲剂体外发酵汇总 - 副本.xlsx'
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
    'xtick.labelsize': 8.8,
    'ytick.labelsize': 8.8,
    'axes.labelsize': 9.6,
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
    if p < 0.10: return f'P={p:.2f}'
    return 'ns'

def add_derived_metrics(df):
    d = df.copy()
    Ac = d['Acetate (mmol/L)']
    Pr = d['Propionate (mmol/L)']
    Ib = d['Isobutyrate (mmol/L)']
    Bu = d['Butyrate (mmol/L)']
    Iv = d['Isovalerate (mmol/L)']
    Va = d['Valerate (mmol/L)']
    Tv = d['Total VFA (mmol/L)']
    d['Acetate_pct'] = Ac / Tv * 100
    d['Propionate_pct'] = Pr / Tv * 100
    d['Butyrate_pct'] = Bu / Tv * 100
    d['BCVFA (mmol/L)'] = Ib + Iv
    # Demeyer (1991) stoichiometric net metabolic hydrogen [2H] (mmol/L)
    d['H2_net_VFA'] = 2 * Ac + 2 * Bu - Pr - Va
    d['H2_per_VFA'] = d['H2_net_VFA'] / Tv
    # Physically exact methane metrics (matching reference protocol):
    # CH4 in Excel is methane volume fraction (%Vol) in cumulative collected gas
    d['CH4_pctVol'] = d['CH4']
    d['CH4_yield'] = d['Total gas production mL/g DM'] * d['CH4'] / 100.0          # mL CH4 / g incubated DM
    d['CH4_intensity'] = d['CH4_yield'] / (d['DM degradation'] / 100.0)            # mL CH4 / g degraded DM
    return d

# 1. Load Excel Main Table & 65-Sample Pivot Mapping
df_main = pd.read_excel(XL_PATH, sheet_name='汇总数据').iloc[:, :21].copy()
df_main = add_derived_metrics(df_main)

wb = openpyxl.load_workbook(XL_PATH, data_only=True)
ws = wb['汇总数据']
reps_65 = []
for r in range(8, 73):
    reps_65.append({
        'rep': ws.cell(r, 23).value, 'month': ws.cell(r, 24).value,
        'stage_p': ws.cell(r, 25).value, 'treatment_p': ws.cell(r, 26).value,
        'donor_p': int(ws.cell(r, 27).value), 'sampleID_p': ws.cell(r, 28).value
    })
sub65 = pd.merge(pd.DataFrame(reps_65), df_main, on='rep', how='left')
sub55_jul = sub65[sub65['month'] == '7月'].copy()

# Also build Full July Donor-Mean Cohort (all 12 July donors, averaging 2 technical reps per donor x treatment)
jul_full_raw = df_main[df_main['date'] == pd.Timestamp('2025-07-01')].copy()
num_cols = [
    'pH', 'DM degradation', 'Total gas production mL/g DM', 'oxidation-reduction potential',
    'CH4_pctVol', 'CH4_yield', 'CH4_intensity',
    'Total VFA (mmol/L)', 'Acetate (mmol/L)', 'Propionate (mmol/L)', 'Butyrate (mmol/L)',
    'BCVFA (mmol/L)', 'A/P', 'Acetate_pct', 'Propionate_pct', 'Butyrate_pct',
    'H2_net_VFA', 'H2_per_VFA'
]
jul12_means = jul_full_raw.groupby(['donor', 'treatment'])[num_cols].mean().reset_index()

def run_paired_stats(df_in, donor_col, treat_col, tag):
    rows = []
    for col in num_cols:
        piv = df_in.pivot(index=donor_col, columns=treat_col, values=col).dropna()
        exp_mbi = 0.5 * (piv['LBI'] + piv['HBI'])
        _, p_s1_w = stats.wilcoxon(piv['LBC'], piv['HBC'])
        _, p_s1_t = stats.ttest_rel(piv['LBC'], piv['HBC'])
        _, p_fr   = stats.friedmanchisquare(piv['LBI'], piv['MBI'], piv['HBI'])
        _, p_lh_w = stats.wilcoxon(piv['LBI'], piv['HBI'])
        _, p_lm_w = stats.wilcoxon(piv['LBI'], piv['MBI'])
        _, p_hm_w = stats.wilcoxon(piv['HBI'], piv['MBI'])
        _, p_add_w = stats.wilcoxon(piv['MBI'], exp_mbi)
        _, p_add_t = stats.ttest_rel(piv['MBI'], exp_mbi)
        rows.append({
            'Cohort': tag, 'n_donors': len(piv), 'Metric': col,
            'LBC_mean': piv['LBC'].mean(), 'LBC_sd': piv['LBC'].std(),
            'HBC_mean': piv['HBC'].mean(), 'HBC_sd': piv['HBC'].std(),
            'p_S1_W': p_s1_w, 'p_S1_T': p_s1_t,
            'LBI_mean': piv['LBI'].mean(), 'LBI_sd': piv['LBI'].std(),
            'MBI_mean': piv['MBI'].mean(), 'MBI_sd': piv['MBI'].std(),
            'HBI_mean': piv['HBI'].mean(), 'HBI_sd': piv['HBI'].std(),
            'Exp_MBI': exp_mbi.mean(),
            'MBI_minus_Exp': (piv['MBI'] - exp_mbi).mean(),
            'MBI_vs_Exp_pct': ((piv['MBI'] - exp_mbi) / (exp_mbi.abs() + 1e-9)).mean() * 100,
            'p_Friedman': p_fr, 'p_LH_W': p_lh_w, 'p_LM_W': p_lm_w, 'p_HM_W': p_hm_w,
            'p_Add_W': p_add_w, 'p_Add_T': p_add_t
        })
    return pd.DataFrame(rows)

st_jul11 = run_paired_stats(sub55_jul, 'donor_p', 'treatment_p', 'July_n11_MetagenomeMatched')
st_jul12 = run_paired_stats(jul12_means, 'donor', 'treatment', 'July_n12_AllDonorsMean')
st_all13 = run_paired_stats(sub65, 'donor_p', 'treatment_p', 'All_n13_MetagenomeMatched')

all_pheno_stats = pd.concat([st_jul11, st_jul12, st_all13], ignore_index=True)
all_pheno_stats.to_csv(os.path.join(TAB_DIR, 'Fig0_TableS0_Complete_Phenotype_Stats.csv'), index=False, encoding='utf-8-sig')

print('=== COHORT 1: July n=11 Metagenome-Matched Paired Phenotypes ===')
show_cols = ['Metric', 'LBC_mean', 'HBC_mean', 'p_S1_W', 'LBI_mean', 'MBI_mean', 'HBI_mean', 'Exp_MBI', 'p_LH_W', 'p_LM_W', 'p_HM_W', 'p_Add_T']
print(st_jul11[show_cols].to_string(index=False, float_format=lambda x: f'{x:.4f}' if abs(x) < 1 else f'{x:.2f}'))

print('\n=== COHORT 2: Full July n=12 Donors (Mean of 2 Tech Reps) Key Verification ===')
key_m = ['pH', 'DM degradation', 'Total gas production mL/g DM', 'oxidation-reduction potential', 'CH4_pctVol', 'CH4_yield', 'CH4_intensity', 'Total VFA (mmol/L)', 'H2_net_VFA']
print(st_jul12[st_jul12['Metric'].isin(key_m)][show_cols].to_string(index=False, float_format=lambda x: f'{x:.4f}' if abs(x) < 1 else f'{x:.2f}'))

# Check per-donor Rescue Gain (MBI - LBI) vs Legacy Deficit (HBI - LBI) on DM degradation
piv_dm = sub55_jul.pivot(index='donor_p', columns='treatment_p', values='DM degradation')
r_res, p_res = stats.spearmanr(piv_dm['HBI'] - piv_dm['LBI'], piv_dm['MBI'] - piv_dm['LBI'])
print(f'\nDonor-level DM Degradation: Legacy Deficit (HBI-LBI) vs Rescue Gain (MBI-LBI): rho={r_res:.3f}, P={p_res:.4f}')

# ==============================================================================
# 2. DRAW PUBLICATION-GRADE FIGURE 0 (FERMENTATION PHENOTYPES — JULY n=11 PAIRED)
# ==============================================================================
fig = plt.figure(figsize=(15.4, 11.8))
outer = gridspec.GridSpec(2, 3, figure=fig, hspace=0.34, wspace=0.26,
                          left=0.06, right=0.98, top=0.945, bottom=0.065)

POS = [0, 1.0, 2.35, 3.35, 4.35]

def plot_paired_pheno(ax, metric, ylabel, tag, title_str, show_exp=False):
    piv = sub55_jul.pivot(index='donor_p', columns='treatment_p', values=metric)
    row = st_jul11[st_jul11['Metric'] == metric].iloc[0]

    # Paired donor lines (Stage 1 & Stage 2)
    for d in piv.index:
        ax.plot([POS[0], POS[1]], [piv.loc[d, 'LBC'], piv.loc[d, 'HBC']], color='#CCCCCC', lw=0.75, alpha=0.65, zorder=1)
        ax.plot([POS[2], POS[3], POS[4]], [piv.loc[d, 'LBI'], piv.loc[d, 'MBI'], piv.loc[d, 'HBI']], color='#CCCCCC', lw=0.75, alpha=0.55, zorder=1)

    data_l = [piv[g].values for g in GRP_ORDER]
    bp = ax.boxplot(data_l, positions=POS, widths=0.48, patch_artist=True, showfliers=False, zorder=2,
                    medianprops=dict(color='#111111', lw=1.6), whiskerprops=dict(color='#444444', lw=0.9),
                    capprops=dict(color='#444444', lw=0.9))
    for patch, g in zip(bp['boxes'], GRP_ORDER):
        patch.set_facecolor(GRP_PAL[g]); patch.set_alpha(0.35); patch.set_edgecolor(GRP_PAL[g]); patch.set_linewidth(1.2)

    rng = np.random.default_rng(42)
    for px, g in zip(POS, GRP_ORDER):
        y = piv[g].values
        x = np.full_like(y, px, dtype=float) + rng.uniform(-0.07, 0.07, len(y))
        ax.scatter(x, y, color=GRP_PAL[g], edgecolor='white', lw=0.5, s=36, zorder=3)

    if show_exp:
        exp_m = row['Exp_MBI']
        ax.scatter([POS[3]], [exp_m], marker='D', s=58, facecolor='gold', edgecolor='#111111', lw=0.9, zorder=5, label='Expected 0.5(LBI+HBI)')

    ax.axvline(1.68, color='#888888', ls='--', lw=0.85, alpha=0.8)
    ax.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)

    ymin, ymax = piv.values.min(), piv.values.max()
    yr = ymax - ymin
    h = yr * 0.035
    def brk(x1, x2, y, txt, col='#222222'):
        ax.plot([x1, x1, x2, x2], [y, y+h, y+h, y], lw=0.85, c=col)
        ax.text((x1+x2)/2, y+h+yr*0.01, txt, ha='center', va='bottom', fontsize=8.0, fontweight='bold' if '*' in txt else 'normal', color=col)

    brk(POS[0], POS[1], ymax + yr*0.05, p_star(row['p_S1_W']))
    brk(POS[2], POS[3], ymax + yr*0.05, p_star(row['p_LM_W']), '#6A4C93' if row['p_LM_W'] < 0.05 else '#444444')
    brk(POS[3], POS[4], ymax + yr*0.18, p_star(row['p_HM_W']), '#C84B31' if row['p_HM_W'] < 0.05 else '#444444')
    brk(POS[2], POS[4], ymax + yr*0.31, p_star(row['p_LH_W']))

    ax.set_ylim(ymin - yr*0.10, ymax + yr*0.48)
    ax.set_xticks(POS); ax.set_xticklabels(GRP_ORDER, fontsize=8.8, fontweight='bold')
    ax.set_ylabel(ylabel, fontsize=9.2)
    ax.text(-0.14, 1.09, tag, transform=ax.transAxes, fontsize=14.0, fontweight='bold', va='top', ha='left')
    ax.set_title(title_str, loc='left', fontsize=10.0, fontweight='bold', pad=10)

# Panels a-d: 4 Core Paired Phenotypes (with physically exact CH4 yield & intensity units!)
plot_paired_pheno(fig.add_subplot(outer[0, 0]), 'pH', 'Fermentation pH', 'a', 'pH recovers in Stage 2 (all HBC buffer)')
plot_paired_pheno(fig.add_subplot(outer[0, 1]), 'DM degradation', 'DM Degradation (%)', 'b', 'DM degradation: lag in LBI, rescued in MBI', show_exp=True)
plot_paired_pheno(fig.add_subplot(outer[0, 2]), 'CH4_yield', r'$\mathrm{CH_4}$ Yield (mL/g incubated DM)', 'c', r'$\mathrm{CH_4}$ yield: transgressive suppression in MBI', show_exp=True)
plot_paired_pheno(fig.add_subplot(outer[1, 0]), 'CH4_intensity', r'$\mathrm{CH_4}$ Intensity (mL/g degraded DM)', 'd', r'$\mathrm{CH_4}$ per unit degraded DM (lowest in MBI)', show_exp=True)

# Panel e: 2D Phase Space — DM Degradation vs CH4 Yield (The "High Digestion + Low Methane" Win-Win!)
ax_e = fig.add_subplot(outer[1, 1])
ax_e.yaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)
ax_e.xaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)

for g in ['LBI', 'MBI', 'HBI']:
    sg = sub55_jul[sub55_jul['treatment_p'] == g]
    x, y = sg['DM degradation'].values, sg['CH4_yield'].values
    ax_e.scatter(x, y, color=GRP_PAL[g], edgecolor='white', lw=0.6, s=55, alpha=0.88, label=f'{g} (n=11)', zorder=3)
    # Mean ± SEM crosshair
    xm, ym = x.mean(), y.mean()
    xs, ys = x.std(ddof=1)/np.sqrt(len(x)), y.std(ddof=1)/np.sqrt(len(y))
    ax_e.errorbar(xm, ym, xerr=xs, yerr=ys, fmt='D', color='#111111', mfc=GRP_PAL[g], ms=8.0, elinewidth=1.8, capsize=3.5, zorder=5)

# Plot theoretical additive midpoint 0.5*(LBI+HBI)
lbi_dm = sub55_jul[sub55_jul['treatment_p']=='LBI']['DM degradation'].mean()
hbi_dm = sub55_jul[sub55_jul['treatment_p']=='HBI']['DM degradation'].mean()
lbi_ch = sub55_jul[sub55_jul['treatment_p']=='LBI']['CH4_yield'].mean()
hbi_ch = sub55_jul[sub55_jul['treatment_p']=='HBI']['CH4_yield'].mean()
mbi_dm = sub55_jul[sub55_jul['treatment_p']=='MBI']['DM degradation'].mean()
mbi_ch = sub55_jul[sub55_jul['treatment_p']=='MBI']['CH4_yield'].mean()
ax_e.plot([lbi_dm, hbi_dm], [lbi_ch, hbi_ch], color='#555555', ls='--', lw=1.2, zorder=2, label='Additive mixing line')
ax_e.scatter([(lbi_dm+hbi_dm)/2], [(lbi_ch+hbi_ch)/2], marker='D', s=68, facecolor='gold', edgecolor='#111111', lw=1.0, zorder=6, label='Expected 0.5(LBI+HBI)')
ax_e.annotate('', xy=(mbi_dm, mbi_ch), xytext=((lbi_dm+hbi_dm)/2, (lbi_ch+hbi_ch)/2),
              arrowprops=dict(arrowstyle='-|>', color='#6A4C93', lw=2.0, mutation_scale=13), zorder=6)

ax_e.text(0.96, 0.05, 'Decoupled Zone:\nHigh DM Digestion\n+ Low Methane', transform=ax_e.transAxes,
          ha='right', va='bottom', fontsize=8.0, fontweight='bold', color='#6A4C93',
          bbox=dict(boxstyle='round,pad=0.3', fc='#F3EEF8', ec='#C5B0DC', lw=0.8))
ax_e.set_xlabel('DM Degradation (%)', fontsize=9.2)
ax_e.set_ylabel(r'$\mathrm{CH_4}$ Yield (mL/g incubated DM)', fontsize=9.2)
ax_e.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=7.4, loc='upper left')
ax_e.text(-0.14, 1.09, 'e', transform=ax_e.transAxes, fontsize=14.0, fontweight='bold', va='top', ha='left')
ax_e.set_title(r'Stage 2 trade-off: MBI achieves high digestion + low $\mathrm{CH_4}$', loc='left', fontsize=10.0, fontweight='bold', pad=10)

# Panel f: Non-Additivity Deviation Forest Plot (MBI vs Expected 0.5*(LBI+HBI), % deviation)
ax_f = fig.add_subplot(outer[1, 2])
f_metrics = [
    ('CH4_intensity', r'$\mathrm{CH_4}$ Intensity (mL/g deg DM)'),
    ('CH4_yield', r'$\mathrm{CH_4}$ Yield (mL/g DM)'),
    ('CH4_pctVol', r'$\mathrm{CH_4}$ Fraction (%Vol)'),
    ('Total gas production mL/g DM', 'Total Gas (mL/g DM)'),
    ('pH', 'pH'),
    ('H2_net_VFA', r'Stoichiometric $[2\mathrm{H}]$'),
    ('Total VFA (mmol/L)', 'Total VFA'),
    ('oxidation-reduction potential', 'ORP (mV)'),
    ('DM degradation', 'DM Degradation'),
]
yf = np.arange(len(f_metrics))
ax_f.axvline(0, color='#333333', ls='--', lw=1.0, zorder=1)
ax_f.xaxis.grid(True, linestyle='-', color='#EFEFEF', lw=0.7, zorder=0)

for i, (mcol, mlab) in enumerate(f_metrics):
    piv = sub55_jul.pivot(index='donor_p', columns='treatment_p', values=mcol)
    exp = 0.5 * (piv['LBI'] + piv['HBI'])
    pct_dev = (piv['MBI'] - exp) / (exp.abs() + 1e-9) * 100
    mu = pct_dev.mean(); sem = pct_dev.std(ddof=1) / np.sqrt(len(pct_dev)); ci = 1.96 * sem
    p_t = stats.ttest_rel(piv['MBI'], exp).pvalue
    col_dot = '#C84B31' if (mu < 0 and p_t < 0.05) else ('#009E73' if (mu > 0 and p_t < 0.05) else '#6A4C93' if p_t < 0.10 else '#888888')
    ax_f.errorbar(mu, i, xerr=ci, fmt='o', color=col_dot, mfc=col_dot, mec='#111111', ms=6.5, elinewidth=1.6, capsize=3.0, zorder=4)
    st = p_star(p_t)
    if st != 'ns':
        xpos = mu - ci - 1.5 if mu < 0 else mu + ci + 1.5
        ha_s = 'right' if mu < 0 else 'left'
        ax_f.text(xpos, i, st, va='center', ha=ha_s, fontsize=8.2, fontweight='bold', color=col_dot)

ax_f.set_yticks(yf); ax_f.set_yticklabels([x[1] for x in f_metrics], fontsize=8.4, fontweight='bold')
ax_f.invert_yaxis()
ax_f.set_xlim(-42, 24)
ax_f.set_xlabel('Non-Additive Deviation: (MBI − Expected) / Expected (%)', fontsize=8.8)
ax_f.text(-0.22, 1.09, 'f', transform=ax_f.transAxes, fontsize=14.0, fontweight='bold', va='top', ha='left')
ax_f.set_title('Transgressive non-additivity in MBI (mean ± 95% CI)', loc='left', fontsize=10.0, fontweight='bold', pad=10)

for ext in ['png', 'pdf', 'svg']:
    fp = os.path.join(FIG_DIR, f'Figure0_Fermentation_Phenotypes.{ext}')
    fig.savefig(fp, dpi=600 if ext == 'png' else 300, bbox_inches='tight')
plt.close()
print('\nFigure 0 (Phenotypes) saved:', os.path.join(FIG_DIR, 'Figure0_Fermentation_Phenotypes.png'))
