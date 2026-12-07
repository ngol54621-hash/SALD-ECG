# Supplementary experimental results: provenance and protocol

The repository README displays the physiological tables and t-SNE figure directly. This document records their sources and the scope of the available evidence.

## Physiological measurements

The eight rows in [the CSV table](../results/physiological_measurements.csv) are transcribed from Table IV, page 9, of the supplied journal manuscript `IoTJ_nie.pdf`. The values were checked against the table labelled `tab:result_ecg_measurements` in `paper3/IoTJ/SALDM_ECG_IoTJ_IEEEbib.tex`. The proposed model retains the source name **SALDM-ECG**.

HR is heart rate derived from mean RR intervals, R-amp is R-wave amplitude, QRS is QRS duration, and QTcF is the Fridericia-corrected QT interval. The manuscript describes these as single-lead waveform measurements. The CSV preserves each reported value and its ± term as a string, avoiding additional rounding or reinterpretation of the source statistics.

The record-level measurement files and extraction script corresponding to this specific table were not located during preparation of this supplement. Therefore, the lead selection, metric-specific valid sample counts, delineation settings, and definition of the ± term cannot be independently verified from the packaged summary. In particular, the sample counts reported for the t-SNE figure must not be used as the valid sample counts for these physiological measurements. The table is a transcription of the reported results, not a newly computed evaluation or a clinical-equivalence test.

## Distribution visualization

[Figure S1 (PDF)](../assets/supplementary/generation_tsne.pdf) is an unchanged copy of `paper3/IoTJ/pdf/generation_embeddings_four_models_hubert_pca64_tsne_3x4.pdf`, corresponding to Figure 5 of the supplied journal manuscript. Its SHA-256 matches the archived PDF in `paper3/inffus/pdf/`. The inline PNG is the existing export of that figure. No embeddings, sample selections, projections, annotations, or model names were changed for this release.

The archived figure-generation report is `paper3/inffus/pdf/generation_embeddings_four_models_hubert_pca64_tsne_3x4_source_data/report.json`. Its relevant settings and panel metadata are available in [generation_tsne_metadata.json](../results/generation_tsne_metadata.json).

| Dataset | Real recordings per panel | Generated recordings per panel |
| :-- | --: | --: |
| PTB-XL | 2,203 | 2,203 |
| CPSC2018 | 686 | 686 |
| SPH | 2,578 | 2,578 |

The feature extractor is frozen HuBERT-ECG Base. PCA to 64 dimensions is fitted on real training data and applied to the real and generated test features. Each real/generated pair is projected jointly, using a separate fit for each panel. The archived protocol specifies no additional normalization or PCA before t-SNE, perplexity 30, PCA initialization, automatic learning rate, Euclidean distance, Barnes–Hut with angle 0.5, 1,000 iterations, and random seed 2026 (scikit-learn 1.7.2). All available test features are used, without label filtering.

Coverage is calculated in the 64-dimensional feature space with k = 5, not from the two-dimensional coordinates. The archived full-model runs use `full_multiscale_dw_seed2026` with classifier-free guidance 1.5. Original generated-test-array hashes are retained in the metadata for provenance; those arrays are not included in this documentation release. The figure and metadata are archived results; no model training, sample generation, or metric recomputation was performed for this update.

## Relationship to the conference results

The conference paper uses the model name **SALD**; the extended-experiment figure and physiological table use **SALDM-ECG**. Source names are retained so that readers can distinguish the two sets of reported results. SPH is an additional dataset beyond the two cohorts in the ICASSP paper.

Several panel annotations differ from Table 1 of the conference paper. The values below use the table's four-decimal precision and the archived figure report, rather than the rounded labels printed in the figure.

| Dataset and model | Conference Table 1 Coverage | Extended-figure Coverage |
| :-- | --: | --: |
| PTB-XL, proposed model | 0.8752 | 0.8751702 |
| CPSC2018, proposed model | 0.7507 | 0.7755103 |
| PTB-XL, DiM-TS | 0.3849 | 0.2541988 |
| CPSC2018, DiM-TS | 0.5807 | 0.2463557 |

The SSSD-ECG and LDM-UNet Coverage values on PTB-XL and CPSC2018 agree with conference Table 1 after rounding. The differing entries above belong to the archived extended evaluations and should not be presented as exact reproductions or replacements of the conference table. The physiological table's run-to-checkpoint mapping was not independently established from the available summary.

## Source checksums

SHA-256 checksums identify the exact supplied sources and copied artwork. The journal manuscript and source LaTeX are referenced for provenance; only the requested supplementary figure and aggregate tables are included here.

| Source | SHA-256 |
| :-- | :-- |
| Conference manuscript (`nie.pdf`) | `0e06f22a58bc600c48fe76e6e2cfd692c16585397d8aedb711677ab44e8e8da7` |
| Journal manuscript (`IoTJ_nie.pdf`) | `23549f1336f84190d029984283fc323530ff21df3a6d986b64d7cc0f1d3d7e29` |
| Journal source LaTeX | `234e34685a5c3fbde61e951d221b5f1596b3e8b9f25b4a49a7d8e0cdb338254d` |
| Original t-SNE PDF | `655e7d8628628e5d336574f9d0a67b4848bf6275d8d7a7fc156d0e03cb38c6e1` |
| Existing t-SNE PNG | `6bb7b4068568ffca0389702c960b2bf24a57f287c2d4a12984cb4ef8ac429866` |
| Archived figure report | `6858d3aa0ba55c4028f1d0b82406d1ba8918a083eb43ac4a3cfde4109182cc52` |
