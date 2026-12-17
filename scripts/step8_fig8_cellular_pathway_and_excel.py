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
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Wedge, FancyArrowPatch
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

# ==============================================================================
# 1. LOAD n=55 METAGENOME CPM + SINGLE-MAG ANNOTATIONS FOR PHYLUM DONUT RINGS
# ==============================================================================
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

# Single-MAG TPM & Taxonomy for Phylum Donut Rings
reads = pd.read_csv(os.path.join(BASE, 'reads.tsv'), sep='\t')
reads['MAG_clean'] = reads['MAG'].str.replace(r'\.fa$', '', regex=True)
rpk = reads[sample_cols].div(reads['len'] / 1000.0, axis=0)
tpm = rpk.div(rpk.sum(axis=0), axis=1) * 1e6
tpm.index = reads['MAG_clean']
g_tpm = pd.DataFrame({g: tpm[cols].mean(axis=1) for g, cols in grp_cols.items()})

bac = pd.read_csv(os.path.join(BASE, 'gtdbtk.bac120.summary.tsv'), sep='\t')[['user_genome', 'classification']]
ar  = pd.read_csv(os.path.join(BASE, 'gtdbtk.ar53.summary.tsv'), sep='\t')[['user_genome', 'classification']]
tax = pd.concat([bac, ar], ignore_index=True)
tax['MAG'] = tax['user_genome'].str.replace(r'.*/', '', regex=True).str.rstrip('.')
tax['Phylum'] = tax['classification'].fillna('').str.split(';').str[1].fillna('Other').str.replace('p__', '', regex=False)
phylum_series = tax.drop_duplicates('MAG').set_index('MAG')['Phylum']

PHYLUM_ORDER = [
    'Bacteroidota', 'Bacillota_A', 'Bacillota_C', 'Pseudomonadota',
    'Desulfobacterota', 'Campylobacterota', 'Methanobacteriota', 'Thermoplasmatota', 'Other'
]
PHYLUM_COLORS = {
    'Bacteroidota':      '#66C2A5',
    'Bacillota_A':       '#FC8D62',
    'Bacillota_C':       '#F4C430',
    'Pseudomonadota':    '#8DA0CB',
    'Desulfobacterota':  '#E78AC3',
    'Campylobacterota':  '#A6D854',
    'Methanobacteriota': '#56B4E9',
    'Thermoplasmatota':  '#9E66AB',
    'Other':             '#D5D8DC',
}

# Feature definitions (aligned 100% with Fig. 5, Fig. 6, Fig. 7 & Table S19)
GENE_DEFS = {
    'GH5_1':  ('cazy', ['GH5_1.hmm']),
    'CBM9':   ('cazy', ['CBM9.hmm', 'CE14.hmm']),
    'pta':    ('kegg', ['K00625', 'K13788', 'K00925']),
    'bcd':    ('kegg', ['K00248']),
    'buk':    ('kegg', ['K00929']),
    'atoD/A': ('kegg', ['K01034', 'K01035']),
    'FeFeA1': ('hyd',  ['FeFeA1']),
    'ldhA':   ('kegg', ['K03778']),
    'lutABC': ('kegg', ['K18928', 'K18929', 'K18930']),
    'pct':    ('kegg', ['K01026']),
    'sdh/frd':('kegg', ['K00239', 'K00240', 'K00244', 'K00245']),
    'NiFe1d': ('hyd',  ['NiFe1d']),
    'MUT':    ('kegg', ['K01847']),
    'mmdA':   ('kegg', ['K11264']),
    'narG':   ('kegg', ['K00370', 'K00371']),
    'nrfA':   ('kegg', ['K03385']),
    'dsrAB':  ('kegg', ['K11180', 'K11181']),
    'fwd':    ('kegg', ['K00200', 'K00201', 'K00202', 'K00672', 'K01499']),
    'mtd/mer':('kegg', ['K00319', 'K00320']),
    'mtrA-H': ('kegg', ['K00577', 'K00578', 'K00580', 'K00581']),
    'mcrABG': ('kegg', ['K00399', 'K00401', 'K00402']),
    'mta/mtm':('kegg', ['K04480', 'K14080', 'K14081', 'K14082', 'K14083', 'K14084', 'K16176', 'K16177', 'K16178', 'K16179']),
    'cdh':    ('kegg', ['K00193', 'K00194', 'K00197']),
}

needed_kegg = sorted({f for src, fs in GENE_DEFS.values() if src == 'kegg' for f in fs})
needed_cazy = sorted({f for src, fs in GENE_DEFS.values() if src == 'cazy' for f in fs})
needed_hyd  = sorted({f for src, fs in GENE_DEFS.values() if src == 'hyd'  for f in fs})

def load_subset(fname, cols):
    hdr = pd.read_csv(os.path.join(BASE, fname), sep='\t', nrows=0).columns.tolist()
    use = ['MAG_ID'] + [c for c in cols if c in hdr]
    df = pd.read_csv(os.path.join(BASE, fname), sep='\t', usecols=use)
    df['MAG'] = df['MAG_ID'].astype(str).str.replace(r'\.fa$', '', regex=True)
    return df.drop_duplicates('MAG').set_index('MAG').drop(columns=['MAG_ID'])

gkegg = load_subset('genome_kegg.xls', needed_kegg)
gcazy = load_subset('genome_cazy.xls', needed_cazy)
ghyd  = load_subset('genome_hyd.xls',  needed_hyd)

def get_3fc(src_tag, feats):
    src_df = {'kegg': kegg_cpm, 'cazy': cazy_cpm, 'hyd': hyd_cpm}[src_tag]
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

def get_phylum_donuts(src_tag, feats):
    gdf = {'kegg': gkegg, 'cazy': gcazy, 'hyd': ghyd}[src_tag]
    valid = [f for f in feats if f in gdf.columns]
    if not valid:
        return {'Other': 1.0}, {'Other': 1.0}
    copies = gdf[valid].sum(axis=1)
    copies = copies[copies > 0]
    common = copies.index.intersection(g_tpm.index)
    if len(common) == 0:
        return {'Other': 1.0}, {'Other': 1.0}
    ph = phylum_series.reindex(common).fillna('Other')
    ph = ph.where(ph.isin(PHYLUM_ORDER[:-1]), 'Other')
    out = {}
    for g in ('MBI', 'HBI'):
        w = copies.loc[common] * g_tpm.loc[common, g]
        s = w.groupby(ph).sum()
        tot = s.sum()
        if tot <= 0:
            out[g] = {'Other': 1.0}
        else:
            out[g] = {p: float(s.get(p, 0.0) / tot) for p in PHYLUM_ORDER if s.get(p, 0.0) > 0}
    return out['MBI'], out['HBI']

GENES, DONUTS, g_rows = {}, {}, []
for gname, (src_tag, feats) in GENE_DEFS.items():
    (f1, f2, f3), (p1, p2, p3) = get_3fc(src_tag, feats)
    GENES[gname] = ((f1, f2, f3), (p1, p2, p3))
    dm, dh = get_phylum_donuts(src_tag, feats)
    DONUTS[gname] = (dm, dh)
    top_m = max(dm.items(), key=lambda x: x[1])[0]
    top_h = max(dh.items(), key=lambda x: x[1])[0]
    g_rows.append({
        'Gene_Module': gname, 'log2FC_LBC_vs_HBC': f1, 'p_S1': p1,
        'log2FC_LBI_vs_HBI': f2, 'p_LH': p2, 'log2FC_MBI_vs_HBI': f3, 'p_HM': p3,
        'Top_Phylum_MBI': top_m, 'Top_Phylum_MBI_Pct': round(dm[top_m]*100, 1),
        'Top_Phylum_HBI': top_h, 'Top_Phylum_HBI_Pct': round(dh[top_h]*100, 1),
    })
pd.DataFrame(g_rows).to_csv(os.path.join(TAB_DIR, 'Fig8_TableS19_Cellular_Pathway_Log2FC.csv'), index=False)

# ==============================================================================
# 2. DRAW GENOME-RESOLVED CELLULAR PATHWAY MAP WITH PHYLUM DONUT RINGS
# ==============================================================================
fig, ax = plt.subplots(figsize=(18.4, 12.6))
ax.set_xlim(0, 108); ax.set_ylim(0, 74)
ax.set_aspect('equal', adjustable='box')
ax.axis('off')

cmap_fc = LinearSegmentedColormap.from_list('fc_map', ['#2C3E8C', '#7986CB', '#F8F9FA', '#F4A261', '#C84B31'])
norm_fc = Normalize(vmin=-1.5, vmax=1.5)

# Outer cell/consortium double membrane
ax.add_patch(FancyBboxPatch((2.0, 5.2), 104.0, 61.0, boxstyle='round,pad=0.5,rounding_size=2.4',
                            facecolor='#F9FBFE', edgecolor='#A9C4DF', lw=2.8, zorder=0))
ax.add_patch(FancyBboxPatch((3.0, 6.2), 102.0, 59.0, boxstyle='round,pad=0.35,rounding_size=1.9',
                            facecolor='white', edgecolor='#D5E3F0', lw=1.1, zorder=0))

# 4 Pastel Functional Zones
zones = [
    (4.2, 36.8, 48.6, 27.2, '#ECF7F4', '#9AD3C4', '1. Polysaccharide Degradation & VFA Rescue (HBI-Dominated ~60–68%)'),
    (54.4, 36.8, 49.4, 27.2, '#FEF4E8', '#F2C08D', r'2. Lactate & Fumarate-Respiring Propionate Axis (LBC-Persistent $\mathit{Mitsuokella/Selenomonas}$)'),
    (4.2, 7.2, 40.2, 28.0, '#F4EFF9', '#C5B0DC', r'3. Auxiliary Competitive $\mathrm{H_2}$ Sinks (Elevated in MBI)'),
    (46.0, 7.2, 57.8, 28.0, '#F1F4F7', '#BCC6D1', r'4. Methanogenesis Pathways (Methylotrophic & Acetoclastic Suppressed in MBI)'),
]
for zx, zy, zw, zh, zfc, zec, ztitle in zones:
    ax.add_patch(FancyBboxPatch((zx, zy), zw, zh, boxstyle='round,pad=0.25,rounding_size=1.1',
                                facecolor=zfc, edgecolor=zec, lw=1.2, alpha=0.88, zorder=1))
    ax.text(zx + 1.0, zy + zh - 0.85, ztitle, fontsize=10.5, fontweight='bold', color='#1A1A1A', va='top', ha='left', zorder=2)

def met_box(x, y, text, fc='#FFFFFF', ec='#333333', w=9.6, h=3.1, fs=9.5, bold=True):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle='round,pad=0.14,rounding_size=0.45',
                                facecolor=fc, edgecolor=ec, lw=1.0, zorder=4))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', color='#111111', zorder=5)

def draw_donut(cx, cy, props, center_txt, r_out=1.18, r_in=0.60):
    start = 90.0
    for ph in PHYLUM_ORDER:
        frac = props.get(ph, 0.0)
        if frac <= 0.005:
            continue
        ang = frac * 360.0
        ax.add_patch(Wedge((cx, cy), r_out, start - ang, start, width=r_out - r_in,
                           facecolor=PHYLUM_COLORS[ph], edgecolor='white', lw=0.45, zorder=6))
        start -= ang
    ax.add_patch(Circle((cx, cy), r_in, facecolor='white', edgecolor='#CBD5E1', lw=0.35, zorder=7))
    ax.text(cx, cy, center_txt, ha='center', va='center', fontsize=6.6, fontweight='bold', color='#1A1A1A', zorder=8)

def gene_node(x, y, label, key, cell_w=1.72, cell_h=1.18, donut_dy=-1.92, label_dy=0.78):
    """Italic gene title + 3-cell Log2FC heat-strip + paired M (MBI) & H (HBI) Phylum Donut Rings."""
    (f1, f2, f3), (p1, p2, p3) = GENES[key]
    fcs, ps = [f1, f2, f3], [p1, p2, p3]
    x0 = x - 1.5 * cell_w
    for k in range(3):
        col = cmap_fc(norm_fc(np.clip(fcs[k], -1.5, 1.5)))
        ax.add_patch(Rectangle((x0 + k*cell_w, y - cell_h/2), cell_w, cell_h,
                               facecolor=col, edgecolor='#222222', lw=0.6, zorder=5))
        st = p_star(ps[k])
        if st:
            txt_c = 'white' if abs(fcs[k]) > 0.72 else '#111111'
            ax.text(x0 + (k + 0.5)*cell_w, y, st, ha='center', va='center', fontsize=6.8, fontweight='bold', color=txt_c, zorder=6)
    ax.text(x, y + label_dy, label, ha='center', va='bottom', fontsize=8.6, fontweight='bold', style='italic', color='#111111', zorder=7)
    dm, dh = DONUTS[key]
    m_lbl = 'M*' if (p3 < 0.05 and f3 > 0) else 'M'
    h_lbl = 'H*' if (p3 < 0.05 and f3 < 0) else 'H'
    draw_donut(x - 1.42, y + donut_dy, dm, m_lbl)
    draw_donut(x + 1.42, y + donut_dy, dh, h_lbl)

def arrow(x1, y1, x2, y2, col='#333333', lw=1.35, style='-|>', rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f'arc3,rad={rad}',
                                 arrowstyle=style, color=col, lw=lw, mutation_scale=11, zorder=3))

def h2_badge(x, y, txt=r'$\mathrm{H_2}$', col='#6A4C93'):
    ax.add_patch(Circle((x, y), radius=1.12, facecolor=col, edgecolor='white', lw=0.85, zorder=6))
    ax.text(x, y, txt, ha='center', va='center', fontsize=7.5, fontweight='bold', color='white', zorder=7)

# ================= ZONE 1: CARBON DEGRADATION & VFA RESCUE =================
met_box(11.0, 54.4, 'Plant Cell Wall\n(Fiber)', fc='#D4EFE8', ec='#009E73', w=10.6, h=3.6)
met_box(29.8, 54.4, 'Pyruvate', fc='#FFFFFF', ec='#333333', w=8.0, h=3.0)
met_box(45.2, 54.4, 'Acetyl-CoA', fc='#FFFFFF', ec='#333333', w=8.8, h=3.0)
met_box(45.2, 42.2, 'Acetate', fc='#D6EAF8', ec='#0072B2', w=8.4, h=3.0)
met_box(29.8, 42.2, 'Butanoyl-CoA', fc='#FFFFFF', ec='#333333', w=9.8, h=3.0)
met_box(11.0, 42.2, 'Butyrate', fc='#D4EFE8', ec='#009E73', w=8.8, h=3.0)

arrow(16.5, 54.4, 25.6, 54.4)
arrow(34.0, 54.4, 40.6, 54.4)
arrow(45.2, 52.7, 45.2, 43.9)
arrow(43.5, 52.7, 34.8, 43.9, rad=-0.10)
arrow(24.7, 42.2, 15.6, 42.2)

gene_node(20.9, 59.5, 'GH5_1', 'GH5_1')
gene_node(20.9, 51.3, 'CBM9 / CE14', 'CBM9')
gene_node(9.8,  49.2, 'FeFeA1 (H2-prod)', 'FeFeA1')
h2_badge(14.8, 48.8, r'$\mathrm{H_2}$', '#0072B2')
gene_node(49.2, 49.4, 'pta / ackA', 'pta')
gene_node(34.5, 49.4, 'bcd', 'bcd')
gene_node(20.3, 45.9, 'buk', 'buk')
gene_node(20.3, 40.1, 'atoD/A', 'atoD/A')

# ================= ZONE 2: LACTATE & PROPIONATE FUMARATE-RESPIRATION =================
met_box(61.5, 54.4, 'Pyruvate', fc='#FFFFFF', ec='#333333', w=8.2, h=3.0)
met_box(79.5, 54.4, 'D/L-Lactate', fc='#FADBD8', ec='#C84B31', w=9.2, h=3.0)
met_box(97.5, 54.4, 'Propionate\n(Acrylate)', fc='#E8DAEF', ec='#6A4C93', w=9.2, h=3.6)
met_box(61.5, 42.2, 'Fumarate', fc='#FFFFFF', ec='#333333', w=8.6, h=3.0)
met_box(79.5, 42.2, 'Succinate', fc='#FFFFFF', ec='#333333', w=8.8, h=3.0)
met_box(97.5, 42.2, 'Propionate\n(Succinate)', fc='#D4EFE8', ec='#009E73', w=9.2, h=3.6)

arrow(65.8, 54.4, 74.7, 54.4, style='<->')
arrow(84.3, 54.4, 92.7, 54.4)
arrow(61.5, 52.7, 61.5, 43.9)
arrow(66.0, 42.2, 74.9, 42.2)
arrow(84.1, 42.2, 92.7, 42.2)

gene_node(70.5, 59.5, 'ldhA', 'ldhA')
gene_node(70.5, 51.3, 'lutABC', 'lutABC')
gene_node(88.5, 59.5, 'pct', 'pct')
gene_node(70.5, 46.2, 'sdh / frd', 'sdh/frd')
gene_node(70.5, 40.1, 'NiFe1d (H2-uptake)', 'NiFe1d')
h2_badge(65.3, 39.3, r'$\mathrm{H_2}$', '#C84B31')
gene_node(88.5, 46.2, 'MUT', 'MUT')
gene_node(88.5, 40.1, 'mmdA', 'mmdA')

# ================= ZONE 3: AUXILIARY COMPETITIVE H2 SINKS =================
met_box(10.2, 24.8, r'$\mathrm{NO_3^-}$', fc='#FFFFFF', ec='#6A4C93', w=6.4, h=3.1)
met_box(24.2, 24.8, r'$\mathrm{NO_2^-}$', fc='#FFFFFF', ec='#6A4C93', w=6.4, h=3.1)
met_box(38.2, 24.8, r'$\mathrm{NH_4^+}$', fc='#E8DAEF', ec='#6A4C93', w=6.8, h=3.1)
arrow(13.6, 24.8, 20.8, 24.8)
arrow(27.6, 24.8, 34.6, 24.8)
gene_node(17.2, 30.2, 'narG', 'narG')
gene_node(31.2, 30.2, 'nrfA', 'nrfA')
h2_badge(31.2, 21.8, r'$\mathrm{H_2}$', '#C84B31')

met_box(11.5, 11.8, r'$\mathrm{SO_4^{2-}}$', fc='#FFFFFF', ec='#6A4C93', w=7.4, h=3.1)
met_box(36.5, 11.8, r'$\mathrm{H_2S}$', fc='#E8DAEF', ec='#6A4C93', w=7.4, h=3.1)
arrow(15.4, 11.8, 32.6, 11.8)
gene_node(24.0, 17.2, 'dsrAB (MBI peak)', 'dsrAB')
h2_badge(24.0, 9.2, r'$\mathrm{H_2}$', '#C84B31')

# ================= ZONE 4: METHANOGENESIS PATHWAYS =================
met_box(55.5, 26.8, r'$\mathrm{CO_2 + 4H_2}$', fc='#FFFFFF', ec='#264653', w=10.2, h=3.1)
met_box(75.5, 26.8, r'$\mathrm{CH_3\mathrm{-}H_4MPT}$', fc='#FFFFFF', ec='#264653', w=10.8, h=3.1)
met_box(96.5, 19.2, r'$\mathrm{CH_4}$' + '\n(Methane)', fc='#D6EAF8', ec='#0072B2', w=10.6, h=4.2)

met_box(55.5, 17.5, 'Methanol /\nMethylamines', fc='#FFFFFF', ec='#264653', w=11.2, h=3.7)
met_box(55.5, 10.0, 'Acetate', fc='#FFFFFF', ec='#264653', w=9.2, h=3.0)

arrow(60.8, 26.8, 69.9, 26.8)
arrow(81.1, 26.8, 91.0, 21.0)
arrow(61.3, 17.5, 91.0, 18.8)
arrow(60.3, 10.0, 91.0, 17.2, rad=0.10)

gene_node(65.4, 31.3, 'fwd / ftr / mch', 'fwd')
gene_node(65.4, 23.8, 'mtd / mer', 'mtd/mer')
gene_node(85.2, 30.8, 'mtrA-H', 'mtrA-H')
gene_node(95.8, 26.5, 'mcrABG', 'mcrABG')
gene_node(75.5, 16.0, 'mta / mtb / mtm (Methylotrophic)', 'mta/mtm')
gene_node(77.5, 9.6, 'cdh (Acetoclastic)', 'cdh', donut_dy=-1.75, label_dy=0.72)
h2_badge(48.8, 26.8, r'$\mathrm{H_2}$', '#6A4C93')

# ================= HEADER, SUBTITLE, 3-CELL KEY & COLORBAR =================
ax.text(2.0, 71.8, 'Genome-resolved cellular metabolic model of carbon rescue and chimeric hydrogen rewiring',
        fontsize=12.8, fontweight='bold', color='#111111', va='center', ha='left')
ax.text(2.0, 68.7, r'Donut Rings: Phylum Contribution in MBI (M) vs. HBI (H)  |  3-Cell Heat-Strips: [LBC/HBC | LBI/HBI | MBI/HBI] $\log_2\mathrm{FC}$ (*P < 0.05, **P < 0.01, ***P < 0.001)',
        fontsize=9.4, color='#444444', va='center', ha='left')

# 3-cell key
kx, ky = 77.8, 71.8
for k, (lab, col) in enumerate([('LBC/HBC', '#C84B31'), ('LBI/HBI', '#F4A261'), ('MBI/HBI', '#7986CB')]):
    ax.add_patch(Rectangle((kx + k*4.8, ky - 0.85), 4.6, 1.7, facecolor=col, edgecolor='#222222', lw=0.7))
    ax.text(kx + k*4.8 + 2.3, ky, lab, ha='center', va='center', fontsize=7.4, fontweight='bold', color='white' if k != 1 else '#111111')
ax.text(kx - 0.7, ky, '3-cell strip:', ha='right', va='center', fontsize=9.2, fontweight='bold', color='#222222')

# Colorbar top right
cax = fig.add_axes([0.825, 0.895, 0.125, 0.016])
sm = ScalarMappable(cmap=cmap_fc, norm=norm_fc); sm.set_array([])
cb = plt.colorbar(sm, cax=cax, orientation='horizontal')
cb.set_label(r'$\log_2\mathrm{FC}$ (vs HBC/HBI)', fontsize=8.7, fontweight='bold')
cb.set_ticks([-1.5, 0, 1.5])
cb.ax.tick_params(labelsize=8.3)

# ================= BOTTOM PHYLUM LEGEND BAR (CENTERED, ZERO CLIPPING) =================
leg_x = 4.2
leg_y = 2.4
for ph in PHYLUM_ORDER:
    ax.add_patch(Rectangle((leg_x, leg_y - 0.55), 1.9, 1.1, facecolor=PHYLUM_COLORS[ph], edgecolor='#444444', lw=0.45))
    ax.text(leg_x + 2.3, leg_y, ph, va='center', ha='left', fontsize=9.0, fontweight='bold', color='#222222')
    leg_x += (2.3 + len(ph) * 0.54 + 1.65)

for ext in ['png', 'pdf', 'svg']:
    fp = os.path.join(FIG_DIR, f'Figure8_Cellular_Metabolic_Rewiring_Map.{ext}')
    fig.savefig(fp, dpi=600 if ext == 'png' else 300, bbox_inches='tight')
plt.close()
print('Upgraded Figure 8 (with Phylum Donut Rings) saved:', os.path.join(FIG_DIR, 'Figure8_Cellular_Metabolic_Rewiring_Map.png'))

# ==============================================================================
# 3. COMPILE ALL SUPPLEMENTARY TABLES INTO ONE UNIFIED EXCEL WORKBOOK
# ==============================================================================
csv_files = sorted(glob.glob(os.path.join(TAB_DIR, '*.csv')))
xlsx_out = os.path.join(PIPE_DIR, 'Supplementary_Tables.xlsx')
index_rows = []
with pd.ExcelWriter(xlsx_out, engine='openpyxl') as writer:
    for idx_i, fp in enumerate(csv_files, 1):
        fname = os.path.basename(fp)
        df_t = pd.read_csv(fp)
        sname = f'S{idx_i:02d}_' + fname.replace('.csv', '').split('_')[-1]
        sname = sname[:31]
        index_rows.append({'Sheet': sname, 'Source_CSV': fname, 'Rows': len(df_t), 'Columns': len(df_t.columns)})
    pd.DataFrame(index_rows).to_excel(writer, sheet_name='00_Contents', index=False)
    for row, fp in zip(index_rows, csv_files):
        df_t = pd.read_csv(fp)
        df_t.to_excel(writer, sheet_name=row['Sheet'], index=False)
print(f'Compiled {len(csv_files)} tables into: {xlsx_out}')
