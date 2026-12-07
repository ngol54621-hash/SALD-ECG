# Supplementary experimental results: sources and protocol

The repository README displays the physiological tables and representative ECG waveforms directly. The model is named **SALD** throughout this supplement, matching the ICASSP manuscript.

## Physiological measurements

The eight rows in [the CSV table](../results/physiological_measurements.csv) are transcribed from Table IV, page 9, of the supplied journal manuscript `IoTJ_nie.pdf`. The values were checked against the corresponding LaTeX table labelled `tab:result_ecg_measurements`. Only the proposed model's display name has been aligned with the conference manuscript; all reported measurements remain unchanged.

HR is heart rate derived from mean RR intervals, R-amp is R-wave amplitude, QRS is QRS duration, and QTcF is the Fridericia-corrected QT interval. The manuscript describes these as single-lead waveform measurements. The CSV preserves each reported value and its ± term as a string, avoiding additional rounding or reinterpretation of the source statistics.

The record-level measurement files and extraction script corresponding to this specific table were not located during preparation of this supplement. Therefore, the lead selection, metric-specific valid sample counts, delineation settings, and definition of the ± term cannot be independently verified from the packaged summary. The physiological table's run-to-checkpoint mapping was not independently established from the available summary. The table is a transcription of the reported results, not a newly computed evaluation or a clinical-equivalence test.

## Representative ECG waveforms

[Figure S1](../assets/supplementary/generated_ecg_waveforms.png) is copied unchanged from the [journal repository's waveform image](https://github.com/ngol54621-hash/SALD-ECGMixer/blob/190b0c865c54679fb40de313db9ba20ed011b95b/assets/generated_ecg_waveforms.png), at commit `190b0c865c54679fb40de313db9ba20ed011b95b`.

The source README describes representative 12-lead, 10-second normal (NORM) ECGs: a real test sample on the left and a generated sample on the right. This repository uses the conference model name **SALD** in the caption. The original image labels are “Real NORM” and “Generated NORM”; its waveform traces, axes, layout, and sample selection are unchanged.

These examples illustrate waveform morphology and rhythm across leads. They are qualitative examples, not population-level evidence or an independent clinical validation. No new training, sample generation, or physiological measurement was performed for this documentation update.

## Source checksums

SHA-256 checksums identify the supplied manuscripts and the reused waveform image.

| Source | SHA-256 |
| :-- | :-- |
| Conference manuscript (`nie.pdf`) | `0e06f22a58bc600c48fe76e6e2cfd692c16585397d8aedb711677ab44e8e8da7` |
| Journal manuscript (`IoTJ_nie.pdf`) | `23549f1336f84190d029984283fc323530ff21df3a6d986b64d7cc0f1d3d7e29` |
| Journal source LaTeX | `234e34685a5c3fbde61e951d221b5f1596b3e8b9f25b4a49a7d8e0cdb338254d` |
| ECG waveform PNG | `88f55dec49cbe0aa843ea8559ae10ca5a9ab61321dac1c4d8f7bf6bc4e18135e` |
