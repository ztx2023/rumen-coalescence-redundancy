import os
import glob
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.cm import ScalarMappable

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

# 1. Load July n=55 Cohort KEGG, CAZyme & Hydrogenase (relative CPM)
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

kegg = pd.read_csv(os.path.join(BASE, 'kegg.all.xls'), sep='\t').set_index('Feature')[sample_cols]
kegg_cpm = kegg.div(kegg.sum(axis=0), axis=1) * 1e6
cazy = pd.read_csv(os.path.join(BASE, 'dbCAN-HMMdb-V11.hmm.xls'), sep='\t').set_index('Feature')[sample_cols]
cazy_cpm = cazy.div(cazy.sum(axis=0), axis=1) * 1e6
hyd = pd.read_csv(os.path.join(BASE, 'hyd1.xls'), sep='\t').set_index('Feature')[sample_cols]
hyd_cpm = hyd.div(hyd.sum(axis=0), axis=1) * 1e6

# Helper to compute 3-contrast Log2FC: [LBC/HBC, LBI/HBI, MBI/HBI] + MBI vs HBI / LBI vs HBI stars
def get_3fc(src_df, feats):
    valid = [f for f in feats if f in src_df.index]
    ser = src_df.loc[valid].sum(axis=0)
    m = {g: ser[grp_cols[g]].mean() for g in GRP_ORDER}
    fc1 = np.log2((m['LBC'] + 1e-4) / (m['HBC'] + 1e-4))
    fc2 = np.log2((m['LBI'] + 1e-4) / (m['HBI'] + 1e-4))
    fc3 = np.log2((m['MBI'] + 1e-4) / (m['HBI'] + 1e-4))
    p1 = stats.mannwhitneyu(ser[grp_cols['LBC']], ser[grp_cols['HBC']]).pvalue
    p2 = stats.mannwhitneyu(ser[grp_cols['LBI']], ser[grp_cols['HBI']]).pvalue
    p3 = stats.mannwhitneyu(ser[grp_cols['MBI']], ser[grp_cols['HBI']]).pvalue
    return (fc1, fc2, fc3), (p1, p2, p3)

# Compute exact 3-contrast Log2FC for every node in our cellular map!
GENES = {
    'CBM9':   get_3fc(cazy_cpm, ['CBM9.hmm']),
    'GH11':   get_3fc(cazy_cpm, ['GH11.hmm']),
    'GH163':  get_3fc(cazy_cpm, ['GH163.hmm']),
    'CE14':   get_3fc(cazy_cpm, ['CE14.hmm']),
    'pta':    get_3fc(kegg_cpm, ['K00625', 'K13788']),
    'ackA':   get_3fc(kegg_cpm, ['K00925']),
    'acat':   get_3fc(kegg_cpm, ['K00626']),
    'bcd':    get_3fc(kegg_cpm, ['K00248']),
    'buk':    get_3fc(kegg_cpm, ['K00929']),
    'atoD/A': get_3fc(kegg_cpm, ['K01034', 'K01035']),
    'ldhA':   get_3fc(kegg_cpm, ['K03778']),
    'lutABC': get_3fc(kegg_cpm, ['K18928', 'K18929', 'K18930']),
    'pct':    get_3fc(kegg_cpm, ['K01026']),
    'frdAB':  get_3fc(kegg_cpm, ['K00244', 'K00245']),
    'MUT':    get_3fc(kegg_cpm, ['K01847']),
    'mmdA':   get_3fc(kegg_cpm, ['K11264']),
    'FeFeA1': get_3fc(hyd_cpm,  ['FeFeA1']),
    'FeFeA3': get_3fc(hyd_cpm,  ['FeFeA3']),
    'NiFe1d': get_3fc(hyd_cpm,  ['NiFe1d']),
    'NiFe4d': get_3fc(hyd_cpm,  ['NiFe4d']),
    'narG':   get_3fc(kegg_cpm, ['K00370', 'K00371']),
    'nrfA':   get_3fc(kegg_cpm, ['K03385']),
    'dsrAB':  get_3fc(kegg_cpm, ['K11180', 'K11181']),
    'fwd':    get_3fc(kegg_cpm, ['K00200', 'K00201', 'K00202']),
    'ftr/mch':get_3fc(kegg_cpm, ['K00672', 'K01499']),
    'mtd/mer':get_3fc(kegg_cpm, ['K00319', 'K00320']),
    'mtrA-H': get_3fc(kegg_cpm, ['K00577', 'K00578', 'K00580', 'K00581']),
    'mcrABG': get_3fc(kegg_cpm, ['K00399', 'K00401', 'K00402']),
    'mta/mtm':get_3fc(kegg_cpm, ['K04480', 'K14080', 'K14081', 'K14082', 'K14083', 'K14084', 'K16176', 'K16177', 'K16178', 'K16179']),
    'cdh':    get_3fc(kegg_cpm, ['K00193', 'K00194', 'K00197']),
}

# Save exact table for Fig 8
g_rows = []
for gname, ((f1, f2, f3), (p1, p2, p3)) in GENES.items():
    g_rows.append({'Gene_Module': gname, 'log2FC_LBC_vs_HBC': f1, 'p_S1': p1,
                   'log2FC_LBI_vs_HBI': f2, 'p_LH': p2, 'log2FC_MBI_vs_HBI': f3, 'p_HM': p3})
pd.DataFrame(g_rows).to_csv(os.path.join(TAB_DIR, 'Fig8_TableS19_Cellular_Pathway_Log2FC.csv'), index=False)

# ==============================================================================
# 2. DRAW PUBLICATION-GRADE FIGURE 8 (CELLULAR LOG2FC PATHWAY MAP — IMAGE 2 STYLE)
# ==============================================================================
fig, ax = plt.subplots(figsize=(16.5, 10.8))
ax.set_xlim(0, 100); ax.set_ylim(0, 68)
ax.axis('off')

# Diverging colormap matching uploaded Image 2 (deep indigo/blue = depleted, white = 0, warm coral/terracotta = enriched)
cmap_fc = LinearSegmentedColormap.from_list('fc_map', ['#2C3E8C', '#7986CB', '#F8F9FA', '#F4A261', '#C84B31'])
norm_fc = Normalize(vmin=-1.5, vmax=1.5)

# Outer cell membrane (double rounded frame, just like Reference Image 2!)
ax.add_patch(FancyBboxPatch((2.0, 2.5), 96.0, 60.5, boxstyle='round,pad=0.6,rounding_size=2.5',
                            facecolor='#FAFCFF', edgecolor='#B0C8E0', lw=3.0, zorder=0))
ax.add_patch(FancyBboxPatch((3.0, 3.5), 94.0, 58.5, boxstyle='round,pad=0.4,rounding_size=2.0',
                            facecolor='white', edgecolor='#D6E4F0', lw=1.2, zorder=0))

# 4 Pastel Functional Zones inside the rumen microbial cell/consortium
zones = [
    (4.2, 35.0, 44.5, 25.5, '#EBF7F4', '#9AD3C4', '1. Polysaccharide Degradation & VFA Rescue (HBI-Dominated ~60–68%)'),
    (50.5, 35.0, 45.3, 25.5, '#FEF3E7', '#F2C08D', r'2. Lactate & Fumarate-Respiring Propionate Axis (LBC-Persistent $\mathit{Mitsuokella/Selenomonas}$)'),
    (4.2, 4.8, 36.5, 28.2, '#F3EEF8', '#C5B0DC', r'3. Competitive Alternative $\mathrm{H_2}$ Sinks (Elevated in MBI)'),
    (42.5, 4.8, 53.3, 28.2, '#F0F3F6', '#BCC6D1', r'4. Methanogenesis Pathways (Methylotrophic & Acetoclastic Suppressed in MBI)'),
]
for zx, zy, zw, zh, zfc, zec, ztitle in zones:
    ax.add_patch(FancyBboxPatch((zx, zy), zw, zh, boxstyle='round,pad=0.3,rounding_size=1.2',
                                facecolor=zfc, edgecolor=zec, lw=1.2, alpha=0.85, zorder=1))
    ax.text(zx + 1.0, zy + zh - 1.4, ztitle, fontsize=9.1, fontweight='bold', color='#1A1A1A', va='top', ha='left', zorder=2)

# Helper: Metabolite box
def met_box(x, y, text, fc='#FFFFFF', ec='#333333', w=9.5, h=3.2, fs=8.3, bold=True):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle='round,pad=0.15,rounding_size=0.5',
                                facecolor=fc, edgecolor=ec, lw=1.0, zorder=4))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', color='#111111', zorder=5)

# Helper: 3-cell Log2FC heatmap strip [LBC/HBC | LBI/HBI | MBI/HBI] + Gene label!
def gene_tile(x, y, label, key, label_pos='top', cell_w=1.85, cell_h=1.45):
    (f1, f2, f3), (p1, p2, p3) = GENES[key]
    fcs = [f1, f2, f3]
    ps  = [p1, p2, p3]
    x0 = x - 1.5 * cell_w
    for k in range(3):
        col = cmap_fc(norm_fc(np.clip(fcs[k], -1.5, 1.5)))
        ax.add_patch(Rectangle((x0 + k*cell_w, y - cell_h/2), cell_w, cell_h,
                               facecolor=col, edgecolor='#222222', lw=0.65, zorder=5))
        st = p_star(ps[k])
        if st:
            txt_c = 'white' if abs(fcs[k]) > 0.75 else '#111111'
            ax.text(x0 + (k + 0.5)*cell_w, y, st, ha='center', va='center', fontsize=6.4, fontweight='bold', color=txt_c, zorder=6)
    if label_pos == 'top':
        ax.text(x, y + cell_h/2 + 0.35, label, ha='center', va='bottom', fontsize=7.8, fontweight='bold', style='italic', color='#111111', zorder=6)
    elif label_pos == 'left':
        ax.text(x0 - 0.35, y, label, ha='right', va='center', fontsize=7.8, fontweight='bold', style='italic', color='#111111', zorder=6)
    elif label_pos == 'bottom':
        ax.text(x, y - cell_h/2 - 0.35, label, ha='center', va='top', fontsize=7.8, fontweight='bold', style='italic', color='#111111', zorder=6)

def arrow(x1, y1, x2, y2, col='#333333', lw=1.35, style='-|>', rad=0.0):
    arr = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f'arc3,rad={rad}',
                          arrowstyle=style, color=col, lw=lw, mutation_scale=11, zorder=3)
    ax.add_patch(arr)

def h2_badge(x, y, txt=r'$\mathrm{H_2}$', col='#6A4C93'):
    ax.add_patch(Circle((x, y), radius=1.25, facecolor=col, edgecolor='white', lw=0.9, zorder=6))
    ax.text(x, y, txt, ha='center', va='center', fontsize=7.0, fontweight='bold', color='white', zorder=7)

# ================= ZONE 1: CARBON DEGRADATION & ACETATE / BUTYRATE RESCUE =================
met_box(11.0, 51.5, 'Plant Cell Wall\n(Fiber)', fc='#D4EFE8', ec='#009E73', w=10.5, h=3.8)
met_box(27.5, 51.5, 'Pyruvate', fc='#FFFFFF', ec='#333333', w=8.2, h=3.1)
met_box(41.5, 51.5, 'Acetyl-CoA', fc='#FFFFFF', ec='#333333', w=9.2, h=3.1)
met_box(41.5, 39.2, 'Acetate', fc='#D6EAF8', ec='#0072B2', w=8.8, h=3.1)
met_box(13.0, 39.2, 'Butyrate', fc='#D4EFE8', ec='#009E73', w=9.0, h=3.1)
met_box(27.5, 39.2, 'Butanoyl-CoA', fc='#FFFFFF', ec='#333333', w=10.0, h=3.1)

arrow(16.4, 51.5, 23.2, 51.5)
arrow(31.8, 51.5, 36.7, 51.5)
arrow(41.5, 49.8, 41.5, 40.9)
arrow(40.2, 49.8, 32.0, 40.9, rad=-0.12)
arrow(22.3, 39.2, 17.7, 39.2)

gene_tile(19.6, 54.0, 'GH11', 'GH11', 'top')
gene_tile(19.6, 48.9, 'CBM9 / CE14', 'CBM9', 'bottom')
gene_tile(44.4, 45.4, 'pta / ackA', 'pta', 'top')
gene_tile(29.8, 45.4, 'bcd', 'bcd', 'top')
gene_tile(20.0, 41.8, 'buk', 'buk', 'top')
gene_tile(20.0, 36.7, 'atoD/A', 'atoD/A', 'bottom')
gene_tile(9.5, 45.4, 'FeFeA1 (H2-prod)', 'FeFeA1', 'top')
h2_badge(14.5, 45.4, r'$\mathrm{H_2}$', '#0072B2')

# ================= ZONE 2: LACTATE & PROPIONATE FUMARATE-RESPIRATION =================
met_box(58.0, 51.5, 'Pyruvate', fc='#FFFFFF', ec='#333333', w=8.2, h=3.1)
met_box(74.5, 51.5, 'D/L-Lactate', fc='#FADBD8', ec='#C84B31', w=9.4, h=3.1)
met_box(90.0, 51.5, 'Propionate\n(Acrylate)', fc='#E8DAEF', ec='#6A4C93', w=9.2, h=3.6)
met_box(58.0, 40.5, 'Fumarate', fc='#FFFFFF', ec='#333333', w=8.6, h=3.1)
met_box(74.5, 40.5, 'Succinate', fc='#FFFFFF', ec='#333333', w=8.8, h=3.1)
met_box(90.0, 40.5, 'Propionate\n(Succinate)', fc='#D4EFE8', ec='#009E73', w=9.2, h=3.6)

arrow(62.3, 51.5, 69.6, 51.5, style='<->')
arrow(79.4, 51.5, 85.2, 51.5)
arrow(58.0, 49.8, 58.0, 42.2)
arrow(62.5, 40.5, 69.9, 40.5)
arrow(79.1, 40.5, 85.2, 40.5)

gene_tile(66.0, 54.0, 'ldhA', 'ldhA', 'top')
gene_tile(66.0, 48.9, 'lutABC', 'lutABC', 'bottom')
gene_tile(82.3, 54.0, 'pct', 'pct', 'top')
gene_tile(66.2, 43.2, 'frdAB', 'frdAB', 'top')
gene_tile(66.2, 37.5, 'NiFe1d (H2-uptake)', 'NiFe1d', 'bottom')
h2_badge(61.4, 37.5, r'$\mathrm{H_2}$', '#C84B31')
gene_tile(82.3, 43.2, 'MUT', 'MUT', 'top')
gene_tile(82.3, 37.5, 'mmdA', 'mmdA', 'bottom')

# ================= ZONE 3: COMPETITIVE ALTERNATIVE H2 SINKS (MBI ELEVATED) =================
met_box(10.0, 23.5, r'$\mathrm{NO_3^-}$', fc='#FFFFFF', ec='#6A4C93', w=6.2, h=3.2)
met_box(22.5, 23.5, r'$\mathrm{NO_2^-}$', fc='#FFFFFF', ec='#6A4C93', w=6.2, h=3.2)
met_box(35.0, 23.5, r'$\mathrm{NH_4^+}$', fc='#E8DAEF', ec='#6A4C93', w=6.6, h=3.2)
arrow(13.3, 23.5, 19.2, 23.5)
arrow(25.8, 23.5, 31.5, 23.5)
gene_tile(16.2, 26.8, 'narG', 'narG', 'top')
gene_tile(28.6, 26.8, 'nrfA', 'nrfA', 'top')
h2_badge(28.6, 20.5, r'$\mathrm{H_2}$', '#C84B31')

met_box(11.0, 11.5, r'$\mathrm{SO_4^{2-}}$', fc='#FFFFFF', ec='#6A4C93', w=7.2, h=3.2)
met_box(33.5, 11.5, r'$\mathrm{H_2S}$', fc='#E8DAEF', ec='#6A4C93', w=7.2, h=3.2)
arrow(14.8, 11.5, 29.7, 11.5)
gene_tile(22.2, 14.5, 'dsrAB (MBI peak)', 'dsrAB', 'top')
h2_badge(22.2, 8.6, r'$\mathrm{H_2}$', '#C84B31')

# ================= ZONE 4: METHANOGENESIS PATHWAYS =================
met_box(50.5, 24.5, r'$\mathrm{CO_2 + 4H_2}$', fc='#FFFFFF', ec='#264653', w=10.0, h=3.2)
met_box(68.5, 24.5, r'$\mathrm{CH_3\mathrm{-}H_4MPT}$', fc='#FFFFFF', ec='#264653', w=10.5, h=3.2)
met_box(88.5, 17.5, r'$\mathrm{CH_4}$' + '\n(Methane)', fc='#D6EAF8', ec='#0072B2', w=10.5, h=4.2)

met_box(50.5, 15.5, 'Methanol /\nMethylamines', fc='#FFFFFF', ec='#264653', w=11.0, h=3.8)
met_box(50.5, 8.2, 'Acetate', fc='#FFFFFF', ec='#264653', w=9.0, h=3.0)

arrow(55.7, 24.5, 63.0, 24.5)
arrow(73.9, 24.5, 83.2, 19.3)
arrow(56.2, 15.5, 83.0, 17.2)
arrow(55.2, 8.2, 83.2, 15.6, rad=0.12)

gene_tile(59.4, 27.4, 'fwd / ftr / mch', 'fwd', 'top')
gene_tile(59.4, 21.4, 'mtd / mer', 'mtd/mer', 'bottom')
gene_tile(78.2, 26.8, 'mtrA-H', 'mtrA-H', 'top')
gene_tile(86.2, 23.0, 'mcrABG', 'mcrABG', 'top')
gene_tile(68.5, 14.2, 'mta / mtb / mtm (Methylotrophic)', 'mta/mtm', 'bottom')
gene_tile(68.5, 8.2, 'cdh (Acetoclastic)', 'cdh', 'bottom')
h2_badge(44.5, 24.5, r'$\mathrm{H_2}$', '#6A4C93')

# ================= HEADER, 3-CELL KEY & COLORBAR =================
ax.text(2.0, 65.4, 'Integrated cellular model of carbon rescue and chimeric hydrogen rewiring',
        fontsize=11.8, fontweight='bold', color='#111111', va='center', ha='left')

# 3-cell tile legend key (cleanly right of title)
kx, ky = 68.5, 65.4
for k, (lab, col) in enumerate([('LBC/HBC', '#C84B31'), ('LBI/HBI', '#F4A261'), ('MBI/HBI', '#7986CB')]):
    ax.add_patch(Rectangle((kx + k*4.6, ky - 0.8), 4.4, 1.6, facecolor=col, edgecolor='#222222', lw=0.7))
    ax.text(kx + k*4.6 + 2.2, ky, lab, ha='center', va='center', fontsize=6.5, fontweight='bold', color='white' if k != 1 else '#111111')
ax.text(kx - 0.6, ky, '3-cell strip:', ha='right', va='center', fontsize=8.0, fontweight='bold', color='#222222')

# Colorbar (top far right, aligned with header)
cax = fig.add_axes([0.84, 0.875, 0.125, 0.016])
sm = ScalarMappable(cmap=cmap_fc, norm=norm_fc); sm.set_array([])
cb = plt.colorbar(sm, cax=cax, orientation='horizontal')
cb.set_label(r'$\log_2\mathrm{FC}$ (vs HBC/HBI)', fontsize=7.6, fontweight='bold')
cb.set_ticks([-1.5, 0, 1.5])
cb.ax.tick_params(labelsize=7.2)

for ext in ['png', 'pdf', 'svg']:
    fp = os.path.join(FIG_DIR, f'Figure8_Cellular_Metabolic_Rewiring_Map.{ext}')
    fig.savefig(fp, dpi=600 if ext == 'png' else 300, bbox_inches='tight')
plt.close()
print('Figure 8 saved:', os.path.join(FIG_DIR, 'Figure8_Cellular_Metabolic_Rewiring_Map.png'))

# ==============================================================================
# 3. COMPILE ALL SUPPLEMENTARY TABLES INTO ONE UNIFIED EXCEL WORKBOOK
# ==============================================================================
csv_files = sorted(glob.glob(os.path.join(TAB_DIR, '*.csv')))
xlsx_out = os.path.join(PIPE_DIR, 'Supplementary_Tables.xlsx')
index_rows = []
with pd.ExcelWriter(xlsx_out, engine='openpyxl') as writer:
    # Reserve index sheet first
    for idx_i, fp in enumerate(csv_files, 1):
        fname = os.path.basename(fp)
        df_t = pd.read_csv(fp)
        # Clean sheet name (max 31 chars)
        sname = f'S{idx_i:02d}_' + fname.replace('.csv', '').split('_')[-1]
        sname = sname[:31]
        index_rows.append({'Sheet': sname, 'Source_CSV': fname, 'Rows': len(df_t), 'Columns': len(df_t.columns)})
    pd.DataFrame(index_rows).to_excel(writer, sheet_name='00_Contents', index=False)
    for row, fp in zip(index_rows, csv_files):
        df_t = pd.read_csv(fp)
        df_t.to_excel(writer, sheet_name=row['Sheet'], index=False)

print(f'Compiled {len(csv_files)} tables into: {xlsx_out}')
