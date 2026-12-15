# Carrier Redundancy Decouples Carbon Rescue from Hydrogen Rewiring During Rumen Microbial Community Coalescence

Official analysis code, processed statistical tables, and sample metadata supporting:

> **Zhang T, Ma Z\*, Li F, Wang L, Zhang Z, Zhang S, Jia Y, Li W, Guan Z.** *Carrier redundancy decouples carbon rescue from hydrogen rewiring during rumen microbial community coalescence.* (2026)

---

## Data Availability

- **NCBI BioProject**: [`PRJNA1578453`](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA1578453)
- **NCBI BioSample Accessions**: `SAMN66206852` – `SAMN66206906` (*n* = 55 paired-donor *in vitro* rumen shotgun metagenomes across 11 Hu sheep donors × 5 treatments: `LBC`, `HBC`, `LBI`, `HBI`, `MBI`)
- **Sample Metadata & Accession Map**: [`data/metadata/NCBI_PRJNA1578453_BioSample_Accessions.tsv`](data/metadata/NCBI_PRJNA1578453_BioSample_Accessions.tsv)
- **Processed Statistical Tables (Supplementary Tables S1–S27)**: [`data/tables/`](data/tables/)

---

## Repository Structure

```text
rumen-coalescence-redundancy/
├── README.md
├── LICENSE
├── requirements.txt
├── scripts/
│   ├── step0_fig0_phenotype_analysis.py            # Fig. 1: Fermentation chemistry, DM degradation, CH4 yield & intensity
│   ├── step1_fig1_legacy_coalescence_decoupling.py # Fig. 2: PCoA, PERMANOVA, FR hierarchy, NNLS coalescence mixing
│   ├── step2_fig2_mag_fates_redundancy_traits.py   # Fig. 3: Two-stage MAG fates, carrier redundancy (N_eff), genomic traits
│   ├── step3_fig3_carbon_vfa_lactate_rescue.py     # Fig. 5: CAZyme biotic rescue, VFA pathways, cryptic bcd turnover
│   ├── step4_fig4_chimeric_h2_economy_network.py   # Fig. 6: Hydrogenase rewiring, NiFe1d carriers, nrfA/dsrAB & methanogenesis
│   ├── step5_fig5_phylogeny_crosskingdom.py        # Fig. 4: GTDB-Tk bac120 phylogeny, cross-kingdom ciliates (Isotricha) & archaea
│   ├── step6_fig6_flagship_mag_blueprint.py        # Fig. 7: Single-genome functional blueprint of 20 flagship MAGs
│   ├── step7_fig7_network_graph_zipi_niche.py      # Fig. 8: Cross-kingdom networks, Zi-Pi keystones, robustness, niche & beta-partitioning
│   ├── step8_fig8_cellular_pathway_and_excel.py    # Fig. S2: Integrated cellular metabolic rewiring model & Excel workbook compiler
│   └── step9_figS1_insilico_knockout.py            # Fig. S1: In silico counterfactual guild removal (500 random-removal permutations)
└── data/
    ├── tables/                                     # 27 processed CSV tables supporting Figs. 1–8 and Figs. S1–S2
    └── metadata/                                   # 55-sample BioSample, SRA, and accession mapping tables
```

---

## Key Ecological Findings

1. **Short-Term Ecological Hysteresis**: Restoring high-buffer chemistry alone (`LBI`, pH 6.85) failed to reverse Stage 1 low-buffer deficits in dry matter degradation (23.73% vs 30.36%) or microbial community structure (84% taxonomic turnover).
2. **Transgressive Carbon–Hydrogen Decoupling**: 1:1 community coalescence (`MBI`) rescued dry matter degradation (28.81%) while transgressively reducing methane yield (−21.2%) and methane intensity (−28.7%, 4.50 vs 6.30 mL/g degraded DM).
3. **Carrier Redundancy ($N_{\text{eff}}$) Predicts Legacy**: Across 323 active CAZymes and hydrogenases, effective carrier redundancy inversely predicted Stage 2 functional legacy ($\rho = -0.510$; cross-stage independent Stage 1 `HBC` $N_{\text{eff}}$: $\rho = -0.514$).
4. **Counterfactual Causal Leverage**: *In silico* removal of the top 8 (10%) `LBC-Persistent` *Bacillota_C* MAGs erased 90.2% of MBI's `NiFe1/FeFe` respiratory uptake advantage ($P = 0.002$, 500 permutations), whereas removing the top 40 (20%) `Biotic-Rescued` *Bacillota_A* MAGs collapsed the 29 rescued CAZymes below LBI ($P = 0.002$).

---

## Requirements & Usage

```bash
pip install -r requirements.txt
```

Scripts were developed and verified on Python 3.11+ (`numpy`, `pandas`, `scipy`, `matplotlib`, `seaborn`, `openpyxl`). Update the input path variables at the top of each script to point to your local metagenome matrix directory before re-running.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
