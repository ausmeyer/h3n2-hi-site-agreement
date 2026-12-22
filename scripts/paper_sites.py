#!/usr/bin/env python3
"""Reference HA1 site lists used for paper-comparison outputs."""

from __future__ import annotations


KOEL2013_H3_SITE_ROWS = [
    {"site": 145, "paper_category": "experimental_cluster_transition", "paper_note": "Koel et al. 2013 reverse-genetics cluster-transition position (site A / RBS-adjacent)."},
    {"site": 155, "paper_category": "experimental_cluster_transition", "paper_note": "Koel et al. 2013 reverse-genetics cluster-transition position (site B / RBS-adjacent)."},
    {"site": 156, "paper_category": "experimental_cluster_transition", "paper_note": "Koel et al. 2013 reverse-genetics cluster-transition position (site B / RBS-adjacent)."},
    {"site": 158, "paper_category": "experimental_cluster_transition", "paper_note": "Koel et al. 2013 reverse-genetics cluster-transition position (site B / RBS-adjacent)."},
    {"site": 159, "paper_category": "experimental_cluster_transition", "paper_note": "Koel et al. 2013 reverse-genetics cluster-transition position (site B / RBS-adjacent)."},
    {"site": 189, "paper_category": "experimental_cluster_transition", "paper_note": "Koel et al. 2013 reverse-genetics cluster-transition position (site B / RBS-adjacent)."},
    {"site": 193, "paper_category": "experimental_cluster_transition", "paper_note": "Koel et al. 2013 reverse-genetics cluster-transition position (site B / RBS-adjacent)."},
]


NEHER2016_H3_SITE_ROWS = [
    {"site": 62, "paper_category": "cluster_transition", "paper_note": "WU95 to SY97 set K62E/V144I/K156Q/E158K/V196A/N276K"},
    {"site": 121, "paper_category": "named_substitution", "paper_note": "FU02 cluster change attributed partly to N121T"},
    {"site": 135, "paper_category": "named_substitution", "paper_note": "Repeated effects include K135E; SI87 to BE89 includes G135N"},
    {"site": 140, "paper_category": "named_substitution", "paper_note": "Repeated effects include K140E"},
    {"site": 144, "paper_category": "cluster_transition", "paper_note": "WU95 to SY97 set K62E/V144I/K156Q/E158K/V196A/N276K"},
    {"site": 145, "paper_category": "koel7_and_cluster_transition", "paper_note": "Koel 7 site; SI87 to BE89 involves N145K"},
    {"site": 155, "paper_category": "koel7", "paper_note": "Koel 7 site listed in paper"},
    {"site": 156, "paper_category": "koel7_and_cluster_transition", "paper_note": "Koel 7 site; WU95 to SY97 set includes K156Q; FU02 change includes Q156H"},
    {"site": 158, "paper_category": "koel7_and_named_substitution", "paper_note": "Koel 7 site; repeated effects include K158R; WU95 to SY97 set includes E158K"},
    {"site": 159, "paper_category": "koel7_and_named_substitution", "paper_note": "Koel 7 site; repeated effects include Y159F; later text discusses position 159"},
    {"site": 186, "paper_category": "cluster_transition", "paper_note": "SI87 to BE89 includes I186S"},
    {"site": 189, "paper_category": "koel7_and_named_substitution", "paper_note": "Koel 7 site; repeated effects include K189N; text notes S189N can be small"},
    {"site": 193, "paper_category": "koel7_and_cluster_transition", "paper_note": "Koel 7 site; SI87 to BE89 includes N193S"},
    {"site": 196, "paper_category": "cluster_transition", "paper_note": "WU95 to SY97 set K62E/V144I/K156Q/E158K/V196A/N276K"},
    {"site": 276, "paper_category": "cluster_transition", "paper_note": "WU95 to SY97 set K62E/V144I/K156Q/E158K/V196A/N276K"},
]


# Primary Harvey comparison: all HA1 positions with posterior inclusion probability
# (PIP) >= 0.95 in the structurally-aware model (Harvey et al. 2023, Results;
# PLoS Comput Biol 19:e1010885, p. 15). The paper reports n = 14:
# site A 131, 135, 144, 145; site B 157, 158, 159, 189, 193; site D 173;
# receptor-binding site 194, 225; near the receptor-binding site 138, 223.
HARVEY2023_PIP95_SITE_ROWS = [
    {"site": 131, "paper_category": "structurally_aware_pip_ge_0.95_site_A", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; antigenic site A."},
    {"site": 135, "paper_category": "structurally_aware_pip_ge_0.95_site_A", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; antigenic site A."},
    {"site": 138, "paper_category": "structurally_aware_pip_ge_0.95_near_rbs", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; located close to the receptor-binding site."},
    {"site": 144, "paper_category": "structurally_aware_pip_ge_0.95_site_A", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; antigenic site A."},
    {"site": 145, "paper_category": "structurally_aware_pip_ge_0.95_site_A", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; antigenic site A."},
    {"site": 157, "paper_category": "structurally_aware_pip_ge_0.95_site_B", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; antigenic site B."},
    {"site": 158, "paper_category": "structurally_aware_pip_ge_0.95_site_B", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; antigenic site B."},
    {"site": 159, "paper_category": "structurally_aware_pip_ge_0.95_site_B", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; antigenic site B."},
    {"site": 173, "paper_category": "structurally_aware_pip_ge_0.95_site_D", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; antigenic site D."},
    {"site": 189, "paper_category": "structurally_aware_pip_ge_0.95_site_B", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; antigenic site B."},
    {"site": 193, "paper_category": "structurally_aware_pip_ge_0.95_site_B", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; antigenic site B."},
    {"site": 194, "paper_category": "structurally_aware_pip_ge_0.95_rbs", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; defined as belonging to the receptor-binding site."},
    {"site": 223, "paper_category": "structurally_aware_pip_ge_0.95_near_rbs", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; located close to the receptor-binding site."},
    {"site": 225, "paper_category": "structurally_aware_pip_ge_0.95_rbs", "paper_note": "Harvey et al. 2023 structurally-aware model; PIP at least 0.95; defined as belonging to the receptor-binding site."},
]

# Canonical Harvey comparison: all 14 HA1 positions with posterior inclusion
# probability (PIP) >= 0.95 in the structurally-aware model (Harvey et al. 2023,
# PLoS Comput Biol 19:e1010885, Results p. 15). The legacy 15-site subset was
# retired under revision Item 20.
WIC2023_H3_SITE_ROWS = HARVEY2023_PIP95_SITE_ROWS


REFERENCE_SET_METADATA = {
    "koel2013": {
        "label": "Koel et al. (2013)",
        "evidence_type": "experimental_reverse_genetics",
        "size": 7,
        "inclusion_rule": "All 7 HA1 positions driving historical H3N2 antigenic cluster transitions in reverse-genetics HI assays (1968-2003).",
        "data_overlap": "Experimental mutagenesis panel; historical era overlaps Bedford et al. (2014) archive.",
    },
    "neher2016": {
        "label": "Neher et al. (2016)",
        "evidence_type": "model_derived_hi",
        "size": 15,
        "inclusion_rule": "Our selection comprises 14 positions named in the discussion of titer drops and the remaining member of the cited Koel group (155), also in Neher et al. (2016), Table S2.",
        "data_overlap": "Includes the Bedford et al. (2014) HI compilation and additional surveillance reports.",
    },
    "harvey2023": {
        "label": "Harvey et al. (2023) PIP >= 0.95",
        "evidence_type": "model_derived_hi",
        "size": 14,
        "inclusion_rule": "All 14 HA1 positions with posterior inclusion probability (PIP) >= 0.95 in the structurally aware Bayesian model (Results p. 15).",
        "data_overlap": "Fitted to a curated subset of the Gregory et al. (2023) Worldwide Influenza Centre (London) HI archive.",
    },
    "shah2024": {
        "label": "Shah et al. (2024) Fig. 4a",
        "evidence_type": "model_derived_hi",
        "size": 30,
        "inclusion_rule": "Union of seasonal top-20 AdaBoost feature-importance HA1 positions aggregated across 14 seasons (2014NH-2020SH; Fig. 4a, verified directly).",
        "data_overlap": "Fitted to 35 biannual Worldwide Influenza Centre (London) reports (2003-2021), overlapping in source and era with the WIC archive.",
    },
}


SHAH2024_H3_SITE_ROWS = [
    {"site": 45, "paper_category": "aggregated_top20_epitope_C", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope C."},
    {"site": 62, "paper_category": "aggregated_top20_epitope_E", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope E."},
    {"site": 122, "paper_category": "aggregated_top20_epitope_A", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope A."},
    {"site": 131, "paper_category": "aggregated_top20_epitope_A", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope A."},
    {"site": 135, "paper_category": "aggregated_top20_epitope_A", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope A."},
    {"site": 138, "paper_category": "aggregated_top20_epitope_A", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope A."},
    {"site": 140, "paper_category": "aggregated_top20_epitope_A", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope A."},
    {"site": 142, "paper_category": "aggregated_top20_epitope_A", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope A."},
    {"site": 144, "paper_category": "aggregated_top20_epitope_A", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope A."},
    {"site": 145, "paper_category": "aggregated_top20_epitope_A", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope A."},
    {"site": 158, "paper_category": "aggregated_top20_epitope_B", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope B."},
    {"site": 159, "paper_category": "aggregated_top20_epitope_B", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope B."},
    {"site": 171, "paper_category": "aggregated_top20_epitope_D", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope D."},
    {"site": 173, "paper_category": "aggregated_top20_epitope_D", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope D."},
    {"site": 183, "paper_category": "aggregated_top20_unknown", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; outside established epitope set."},
    {"site": 186, "paper_category": "aggregated_top20_epitope_B", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope B."},
    {"site": 189, "paper_category": "aggregated_top20_epitope_B", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope B."},
    {"site": 193, "paper_category": "aggregated_top20_epitope_B", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope B."},
    {"site": 194, "paper_category": "aggregated_top20_epitope_B", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope B."},
    {"site": 196, "paper_category": "aggregated_top20_epitope_B", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope B."},
    {"site": 197, "paper_category": "aggregated_top20_epitope_B", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope B."},
    {"site": 208, "paper_category": "aggregated_top20_epitope_D", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope D."},
    {"site": 213, "paper_category": "aggregated_top20_epitope_D", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope D."},
    {"site": 219, "paper_category": "aggregated_top20_epitope_D", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope D."},
    {"site": 223, "paper_category": "aggregated_top20_unknown", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; outside established epitope set."},
    {"site": 225, "paper_category": "aggregated_top20_unknown", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; outside established epitope set."},
    {"site": 241, "paper_category": "aggregated_top20_unknown", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; outside established epitope set."},
    {"site": 261, "paper_category": "aggregated_top20_epitope_E", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope E."},
    {"site": 269, "paper_category": "aggregated_top20_unknown", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; outside established epitope set."},
    {"site": 311, "paper_category": "aggregated_top20_epitope_C", "paper_note": "Aggregated across seasonal top-20 sites in Fig. 4a; epitope C."},
]
