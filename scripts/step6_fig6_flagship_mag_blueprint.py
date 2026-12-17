import os
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap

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
    'axes.linewidth': 0.8,
    'axes.edgecolor': '#222222',
    'xtick.labelsize': 9.5,
    'ytick.labelsize': 9.5,
    'axes.labelsize': 10.7,
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'svg.fonttype': 'none',
})

# 1. Load July n=55 Fates & Select 20 Flagship MAGs across 3 Ecological Guilds
fates = pd.read_csv(os.path.join(TAB_DIR, 'Fig2_TableS3_TwoStage_MAG_Fates.csv'), index_col=0)
reads = pd.read_csv(os.path.join(BASE, 'reads.tsv'), sep='\t')
reads['MAG_clean'] = reads['MAG'].str.replace(r'\.fa$', '', regex=True)
mag_len_mb = pd.Series(reads['len'].values / 1e6, index=reads['MAG_clean'])

# Guild 1: Top 9 annotated Biotic-Rescued MAGs by HBI TPM + top Pyramidobacter Rescuer
gk_ids = set(pd.read_csv(os.path.join(BASE, 'genome_kegg.xls'), sep='\t', usecols=['MAG_ID'])['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.'))
resc_all = fates[(fates['TwoStage_Fate'] == 'Biotic-Rescued (Rescuer)') & (fates.index.isin(gk_ids))].sort_values('HBI', ascending=False)
top_resc = resc_all.head(9).index.tolist()
pyr = resc_all[resc_all['Genus'] == 'Pyramidobacter']
if len(pyr) > 0 and pyr.index[0] not in top_resc:
    top_resc.append(pyr.index[0])
else:
    top_resc = resc_all.head(10).index.tolist()

# Guild 2: Top 7 LBC-Persistent MAGs in MBI
pers_all = fates[fates['TwoStage_Fate'] == 'LBC-Persistent in MBI'].sort_values('MBI', ascending=False)
top_pers = pers_all.head(7).index.tolist()

# Guild 3: All 3 Transgressive MBI-Emergent MAGs
trans_ids = [m for m in ['RD30-12.Bin127', 'HUN_Arcobacter_butzleri_7h1h', 'CADAKK01'] if m in fates.index]

flagship_ids = top_resc + top_pers + trans_ids
guild_labels = (['Biotic-Rescued'] * len(top_resc) +
                ['LBC-Persistent'] * len(top_pers) +
                ['MBI-Transgressive'] * len(trans_ids))
print(f'Selected {len(flagship_ids)} flagship MAGs: Rescuer={len(top_resc)}, LBC-Persist={len(top_pers)}, Transgressive={len(trans_ids)}')

# 2. Extract CAZyme substrate copies per flagship MAG
gc = pd.read_csv(os.path.join(BASE, 'genome_cazy.xls'), sep='\t')
gc['MAG_clean'] = gc['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
gc = gc[gc['MAG_clean'].isin(flagship_ids)].drop_duplicates('MAG_clean').set_index('MAG_clean')
c_cols = [c for c in gc.columns if c != 'MAG_ID']
base_fam = pd.Series(c_cols, index=c_cols).str.replace(r'\.hmm$', '', regex=True).str.replace(r'_\d+$', '', regex=True)

SUB_GUILDS = {
    'Cellulose': {'GH5', 'GH6', 'GH8', 'GH9', 'GH44', 'GH45', 'GH48', 'GH124'},
    'Hemicell.': {'GH10', 'GH11', 'GH26', 'GH30', 'GH43', 'GH51', 'GH53', 'GH67', 'GH74', 'GH115', 'CE1', 'CE2', 'CE4', 'CE6', 'CE7'},
    'Pectin': {'GH28', 'GH78', 'GH88', 'GH105', 'PL1', 'PL9', 'PL11', 'CE8', 'CE12'},
    'Starch': {'GH13', 'GH14', 'GH15', 'GH57', 'GH77', 'GH97'},
    'Oligosacch.': {'GH1', 'GH2', 'GH3', 'GH29', 'GH31', 'GH32', 'GH35', 'GH36', 'GH38', 'GH39', 'GH42'},
}
cazy_mat = pd.DataFrame(0.0, index=flagship_ids, columns=list(SUB_GUILDS.keys()))
for gn, fset in SUB_GUILDS.items():
    mc = base_fam[base_fam.isin(fset)].index.tolist()
    cazy_mat[gn] = gc[mc].reindex(flagship_ids).fillna(0).sum(axis=1)

# 3. Extract Hydrogenase copies per flagship MAG
gh = pd.read_csv(os.path.join(BASE, 'genome_hyd.xls'), sep='\t')
gh['MAG_clean'] = gh['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
gh = gh[gh['MAG_clean'].isin(flagship_ids)].drop_duplicates('MAG_clean').set_index('MAG_clean')

# 4. Extract KEGG VFA / Lactate / H2-sink / Acid-Tolerance copies per flagship MAG
gk_hdr = pd.read_csv(os.path.join(BASE, 'genome_kegg.xls'), sep='\t', nrows=0).columns.tolist()
KEGG_MODULES = {
    'Acetate (pta/ackA)': ['K00625', 'K00925', 'K13788'],
    'Butyrate (bcd/buk)': ['K00248', 'K00634', 'K00929', 'K01034', 'K01035'],
    'Prop. Succ (MUT)': ['K01847', 'K01848', 'K01849', 'K11264'],
    'Prop. Acryl (pct)': ['K01026'],
    'Lactate (ldh/ldhA)': ['K00016', 'K03778'],
    'Lac. Util (lutABC)': ['K18928', 'K18929', 'K18930'],
    'Fumarate/Succ. (sdh/frd)': ['K00239', 'K00240', 'K00244', 'K00245'],
    'NO3/NO2 (nrfA/narG)': ['K03385', 'K00370', 'K00371'],
    'ADI Acid Def. (arcABC)': ['K01478', 'K00611', 'K00926'],
    'ATPase (F0F1)': ['K02108', 'K02109', 'K02110', 'K02111', 'K02112', 'K02113', 'K02114', 'K02115'],
    'ADI (arcABC)': ['K01478', 'K00611', 'K00926'],
}
need_kos = sorted({k for ks in KEGG_MODULES.values() for k in ks if k in gk_hdr})
gk = pd.read_csv(os.path.join(BASE, 'genome_kegg.xls'), sep='\t', usecols=['MAG_ID'] + need_kos)
gk['MAG_clean'] = gk['MAG_ID'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
gk = gk[gk['MAG_clean'].isin(flagship_ids)].drop_duplicates('MAG_clean').set_index('MAG_clean')

# Build Metabolic Matrix (binary/copy count)
met_cols = [
    'Acetate (pta/ackA)', 'Butyrate (bcd/buk)', 'Prop. Succ (MUT)', 'Prop. Acryl (pct)',
    'Lactate (ldh/ldhA)', 'Lac. Util (lutABC)',
    'FeFe H2-prod', 'FeFeA3 Bifurc', 'NiFe1d H2-uptake', 'NiFe4d',
    'Fumarate/Succ. (sdh/frd)', 'NO3/NO2 (nrfA/narG)', 'ADI Acid Def. (arcABC)'
]
met_mat = pd.DataFrame(0.0, index=flagship_ids, columns=met_cols)
for mname in ['Acetate (pta/ackA)', 'Butyrate (bcd/buk)', 'Prop. Succ (MUT)', 'Prop. Acryl (pct)',
              'Lactate (ldh/ldhA)', 'Lac. Util (lutABC)', 'Fumarate/Succ. (sdh/frd)', 'NO3/NO2 (nrfA/narG)', 'ADI Acid Def. (arcABC)']:
    vk = [k for k in KEGG_MODULES[mname] if k in gk.columns]
    met_mat[mname] = gk[vk].reindex(flagship_ids).fillna(0).sum(axis=1)

met_mat['FeFe H2-prod'] = gh[[c for c in ['FeFeA1', 'FeFeA2', 'FeFeB'] if c in gh.columns]].reindex(flagship_ids).fillna(0).sum(axis=1)
met_mat['FeFeA3 Bifurc'] = gh['FeFeA3'].reindex(flagship_ids).fillna(0) if 'FeFeA3' in gh.columns else 0
met_mat['NiFe1d H2-uptake'] = gh['NiFe1d'].reindex(flagship_ids).fillna(0) if 'NiFe1d' in gh.columns else 0
met_mat['NiFe4d'] = gh['NiFe4d'].reindex(flagship_ids).fillna(0) if 'NiFe4d' in gh.columns else 0

atp_v = gk[[k for k in KEGG_MODULES['ATPase (F0F1)'] if k in gk.columns]].reindex(flagship_ids).fillna(0).sum(axis=1)
adi_v = gk[[k for k in KEGG_MODULES['ADI (arcABC)'] if k in gk.columns]].reindex(flagship_ids).fillna(0).sum(axis=1)
len_v = mag_len_mb.reindex(flagship_ids).fillna(0)

# Save full blueprint table
bp_out = fates.loc[flagship_ids, ['Phylum', 'Genus'] + GRP_ORDER].copy()
bp_out['Guild'] = guild_labels
bp_out['Genome_Mb'] = len_v
bp_out['ATPase_F0F1'] = atp_v
bp_out['ADI_arcABC'] = adi_v
bp_out = bp_out.join(cazy_mat).join(met_mat)
bp_out.to_csv(os.path.join(TAB_DIR, 'Fig6_TableS15_Flagship_MAG_Blueprint.csv'))

# ==============================================================================
# 5. DRAW PUBLICATION-GRADE FIGURE 6 (4-TRACK GENOME-RESOLVED BLUEPRINT)
# ==============================================================================
fig = plt.figure(figsize=(16.2, 9.6))
gs = gridspec.GridSpec(2, 4, figure=fig, height_ratios=[14, 0.75], width_ratios=[1.25, 1.15, 2.75, 0.95],
                       hspace=0.06, wspace=0.14, left=0.17, right=0.98, top=0.88, bottom=0.14)

ax_ab  = fig.add_subplot(gs[0, 0])
ax_cz  = fig.add_subplot(gs[0, 1], sharey=ax_ab)
ax_mt  = fig.add_subplot(gs[0, 2], sharey=ax_ab)
ax_tr  = fig.add_subplot(gs[0, 3], sharey=ax_ab)
ax_abi = fig.add_subplot(gs[1, 0])

n_mags = len(flagship_ids)
y_idx = np.arange(n_mags)
n_g1 = len(top_resc)
n_g2 = len(top_pers)

# Clean MAG y-labels (Genus + short ID)
def short_mag_label(mid):
    gen = fates.loc[mid, 'Genus']
    if mid == 'HUN_Mitsuokella_jalaludinii_DSM_13811': return r'$\mathit{Mitsuokella\ jalaludinii}$'
    if mid == 'HUN_Arcobacter_butzleri_7h1h': return r'$\mathit{Aliarcobacter\ butzleri}$'
    short_id = mid.split('_')[-1] if len(mid) > 14 else mid
    gen_esc = gen.replace('_', r'\_').replace('-', r'\mathrm{-}')
    return rf'$\mathit{{{gen_esc}}}$ ({short_id})'

ylabels = [short_mag_label(m) for m in flagship_ids]

# Track 1: Two-Stage Abundance Profile (Row Z-score)
cmap_ab = LinearSegmentedColormap.from_list('teal_coral', ['#264653', '#2A9D8F', '#F7F7F7', '#F4A261', '#C84B31'])
ab_raw = fates.loc[flagship_ids, GRP_ORDER].values
ab_z = (ab_raw - ab_raw.mean(axis=1, keepdims=True)) / (ab_raw.std(axis=1, keepdims=True) + 1e-9)
im_ab = ax_ab.imshow(ab_z, aspect='auto', cmap=cmap_ab, vmin=-1.6, vmax=1.6)
ax_ab.axvline(1.5, color='white', lw=2.0, ls='--')
ax_ab.axhline(n_g1 - 0.5, color='#111111', lw=1.8)
ax_ab.axhline(n_g1 + n_g2 - 0.5, color='#111111', lw=1.8)
ax_ab.set_xticks(range(5)); ax_ab.set_xticklabels(GRP_ORDER, fontsize=10.2, fontweight='bold')
ax_ab.tick_params(axis='x', length=0, pad=3)
ax_ab.set_yticks(y_idx); ax_ab.set_yticklabels(ylabels, fontsize=9.6)
# Color y-tick labels by guild!
guild_txt_cols = ['#005082']*n_g1 + ['#A6341B']*n_g2 + ['#5B2C6F']*len(trans_ids)
for lbl_obj, c_t in zip(ax_ab.get_yticklabels(), guild_txt_cols):
    lbl_obj.set_color(c_t)
ax_ab.set_title('a  Two-stage abundance\n(Row Z-score)', loc='left', fontsize=11.4, fontweight='bold', pad=10)

# Treatment color blocks directly under Track 1
ax_abi.set_xlim(-0.5, 4.5); ax_abi.set_ylim(0, 1); ax_abi.axis('off')
for ci, g in enumerate(GRP_ORDER):
    ax_abi.add_patch(Rectangle((ci - 0.38, 0.15), 0.76, 0.70, facecolor=GRP_PAL[g], edgecolor='#222222', lw=0.6))

# Guild bracket labels on far left
fig.text(0.012, 0.69, 'Biotic-Rescued\n(HBC → MBI)', rotation=90, va='center', ha='center', fontsize=10.4, fontweight='bold', color='#0072B2')
fig.text(0.012, 0.39, 'LBC-Persistent\nin MBI', rotation=90, va='center', ha='center', fontsize=10.4, fontweight='bold', color='#C84B31')
fig.text(0.012, 0.21, 'MBI\nEmergent', rotation=90, va='center', ha='center', fontsize=10.0, fontweight='bold', color='#6A4C93')

# Track 2: CAZyme Substrate Copy Count Bubble Matrix
ax_cz.set_xlim(-0.5, len(SUB_GUILDS) - 0.5)
ax_cz.axhline(n_g1 - 0.5, color='#111111', lw=1.8)
ax_cz.axhline(n_g1 + n_g2 - 0.5, color='#111111', lw=1.8)
cz_vals = cazy_mat.values
for i in range(n_mags):
    for j in range(cz_vals.shape[1]):
        v = cz_vals[i, j]
        if v > 0:
            sz = 22 + min(v, 40) * 4.5
            ax_cz.scatter(j, i, s=sz, color='#00A896', alpha=0.85, edgecolor='#1D6F63', lw=0.6, zorder=3)
            ax_cz.text(j, i, f'{int(v)}', ha='center', va='center', fontsize=7.5, color='white' if v >= 12 else '#111111', fontweight='bold', zorder=4)
        else:
            ax_cz.scatter(j, i, s=8, color='#E5E5E5', zorder=2)
ax_cz.set_xticks(range(len(SUB_GUILDS)))
ax_cz.set_xticklabels(list(SUB_GUILDS.keys()), rotation=35, ha='right', fontsize=9.6, fontweight='bold')
ax_cz.tick_params(axis='y', left=False, labelleft=False)
ax_cz.spines['left'].set_visible(False)
ax_cz.grid(True, axis='both', color='#F2F2F2', lw=0.6, zorder=0)
ax_cz.set_title('b  CAZyme gene copies\n(by substrate)', loc='left', fontsize=11.4, fontweight='bold', pad=10)

# Track 3: Metabolic Module Matrix (VFA, Lactate, Hydrogenases, H2-Sinks)
ax_mt.set_xlim(-0.5, len(met_cols) - 0.5)
ax_mt.axhline(n_g1 - 0.5, color='#111111', lw=1.8)
ax_mt.axhline(n_g1 + n_g2 - 0.5, color='#111111', lw=1.8)
ax_mt.axvline(5.5, color='#BBBBBB', ls='--', lw=0.9)
ax_mt.axvline(9.5, color='#BBBBBB', ls='--', lw=0.9)

# Color-code module columns by functional block: VFA/Lac = blue/teal, Hyd = terracotta, H2-sink/Meth = purple
col_colors = (['#0072B2']*4 + ['#E69F00']*2 +
              ['#2A9D8F', '#2A9D8F', '#C84B31', '#264653'] +
              ['#6A4C93', '#6A4C93', '#8B4513'])
mt_vals = met_mat.values
for i in range(n_mags):
    for j in range(mt_vals.shape[1]):
        v = mt_vals[i, j]
        if v > 0:
            sz = 55 + min(v, 8) * 14
            ax_mt.scatter(j, i, s=sz, marker='s', color=col_colors[j], alpha=0.88, edgecolor='#222222', lw=0.5, zorder=3)
            ax_mt.text(j, i, f'{int(v)}', ha='center', va='center', fontsize=7.7, color='white', fontweight='bold', zorder=4)
        else:
            ax_mt.scatter(j, i, s=10, marker='s', color='#EFEFEF', zorder=2)

ax_mt.set_xticks(range(len(met_cols)))
ax_mt.set_xticklabels(met_cols, rotation=38, ha='right', fontsize=9.3, fontweight='bold')
ax_mt.tick_params(axis='y', left=False, labelleft=False)
ax_mt.spines['left'].set_visible(False)
ax_mt.grid(True, axis='both', color='#F2F2F2', lw=0.6, zorder=0)
ax_mt.set_title(r'c  Single-genome VFA, lactate, hydrogenase & $\mathrm{H_2}$-sink repertoire', loc='left', fontsize=11.4, fontweight='bold', pad=10)

# Track 4: Acid-Tolerance (F0F1-ATPase & Genome Mb) Horizontal Bar Track
ax_tr.axhline(n_g1 - 0.5, color='#111111', lw=1.8)
ax_tr.axhline(n_g1 + n_g2 - 0.5, color='#111111', lw=1.8)
ax_tr.barh(y_idx - 0.18, atp_v.values, height=0.34, color='#C84B31', alpha=0.85, label=r'$\mathrm{F_0F_1}$-ATPase', zorder=3)
ax_tr.barh(y_idx + 0.18, len_v.values, height=0.34, color='#0072B2', alpha=0.78, label='Genome (Mb)', zorder=3)
ax_tr.set_xlim(0, max(atp_v.max(), len_v.max()) * 1.25)
ax_tr.set_xlabel('Gene Copies / Mb', fontsize=10.2, fontweight='bold')
ax_tr.tick_params(axis='y', left=False, labelleft=False)
ax_tr.spines['left'].set_visible(False)
ax_tr.xaxis.grid(True, color='#EFEFEF', lw=0.7, zorder=0)
ax_tr.legend(frameon=True, facecolor='white', edgecolor='#DDDDDD', fontsize=8.5, loc='lower right')
ax_tr.set_title('d  Acid pump &\ngenome size', loc='left', fontsize=11.4, fontweight='bold', pad=10)

# Colorbar for Track 1 cleanly at bottom left
cax = fig.add_axes([0.17, 0.045, 0.16, 0.016])
cb = plt.colorbar(im_ab, cax=cax, orientation='horizontal')
cb.set_label('Abundance Z-score', fontsize=9.3)
cb.ax.tick_params(labelsize=8.7)

for ext in ['png', 'pdf', 'svg']:
    fp = os.path.join(FIG_DIR, f'Figure6_Flagship_MAG_Blueprint.{ext}')
    fig.savefig(fp, dpi=600 if ext == 'png' else 300, bbox_inches='tight')
plt.close()
print('Figure 6 saved:', os.path.join(FIG_DIR, 'Figure6_Flagship_MAG_Blueprint.png'))
