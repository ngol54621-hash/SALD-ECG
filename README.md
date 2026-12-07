# SALD: Structure-Aware Latent Diffusion for ECG Synthesis

**Submitted to ICASSP 2027.**

SALD generates multi-label ECGs using a VAE and the PhysioDiT denoiser, combining multi-scale morphology and rhythm modeling.

![Model architecture](assets/architecture.png)

## Supplementary experimental results

Additional physiological measurements and representative ECG waveforms complement the ICASSP submission. See the [data and figure sources](docs/supplementary-results.md) for provenance.

### Physiological measurements

The tables compare real ECGs with synthetic ECGs from representative generators. Values and their ± terms are reproduced as reported in the source table.

#### PTB-XL

| Model | HR (bpm) | R-amp (mV) | QRS (ms) | QTcF (ms) |
| :-- | --: | --: | --: | --: |
| Real data | 74.4 ± 17.7 | 0.67 ± 0.37 | 114 ± 38 | 382 ± 81 |
| SSSD-ECG | 74.2 ± 14.2 | 0.56 ± 0.29 | 115 ± 40 | 407 ± 69 |
| Pulse2Pulse | 68.2 ± 14.6 | 0.57 ± 0.32 | 105 ± 25 | 329 ± 85 |
| **SALD (Ours)** | **73.2 ± 15.7** | **0.63 ± 0.33** | **111 ± 37** | **385 ± 74** |

#### CPSC2018

| Model | HR (bpm) | R-amp (mV) | QRS (ms) | QTcF (ms) |
| :-- | --: | --: | --: | --: |
| Real data | 81.1 ± 20.9 | 0.69 ± 0.46 | 113 ± 34 | 362 ± 90 |
| SSSD-ECG | 75.8 ± 16.1 | 0.50 ± 0.23 | 142 ± 39 | 426 ± 59 |
| Pulse2Pulse | 68.0 ± 17.3 | 0.41 ± 0.14 | 114 ± 17 | 266 ± 54 |
| **SALD (Ours)** | **81.7 ± 17.2** | **0.65 ± 0.29** | **110 ± 36** | **384 ± 83** |

**HR:** heart rate derived from mean RR intervals; **R-amp:** R-wave amplitude; **QRS:** QRS duration; **QTcF:** Fridericia-corrected QT interval. All units are shown in the column headers. **[Download the table as CSV](results/physiological_measurements.csv).**

On PTB-XL, the proposed model's R-wave amplitude (0.63 mV) and QTcF (385 ms) are close to the real-data references (0.67 mV and 382 ms). On CPSC2018, the corresponding heart rates are 81.7 and 81.1 bpm. These descriptive measurements complement the feature-space evaluation; they do not establish clinical equivalence.

### Real and generated ECG waveforms

![Real and SALD-generated 12-lead ECG waveforms](assets/supplementary/generated_ecg_waveforms.png)

**Figure S1.** Representative 12-lead, 10-second normal (NORM) ECGs: a real test sample on the left and a SALD-generated sample on the right. The figure illustrates waveform morphology and rhythm across the 12 leads.

[Download the full-resolution waveform figure](assets/supplementary/generated_ecg_waveforms.png).

## Setup

Linux, Python 3.10 and an NVIDIA GPU are required. CUDA extensions may require a matching CUDA toolkit and C++ compiler.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install --no-build-isolation -r requirements.txt
```

## Data

Download [PTB-XL 1.0.1](https://physionet.org/content/ptb-xl/1.0.1/) (`ptbxl_database.csv` and `records500/`) or [CPSC2018](http://2018.icbeb.org/Challenge.html) (original MAT records and `REFERENCE.csv`).

```bash
python src/scripts/preprocess_ptbxl.py --raw-dir /path/to/ptb-xl
python src/scripts/preprocess_cpsc2018.py --raw-dir /path/to/CPSC2018
```

Prepared arrays are saved under `data/`. Each ECG contains eight leads and 1,000 samples at 100 Hz. PTB-XL uses the official folds; CPSC2018 uses the supplied fixed split table. Paths can be changed in `src/configs/`.

## Training and generation

Run from the repository root:

```bash
export CUDA_VISIBLE_DEVICES=0
python src/scripts/train_vae.py --run-name vae_run
python src/scripts/train_dm.py --vae-run vae_run --run-name dm_run
python src/scripts/generate_dataset.py \
  --vae-run vae_run --dm-run dm_run --run-name samples --devices cuda:0
```

The default dataset is PTB-XL. For CPSC2018, add `--config src/configs/physiodit_cpsc2018_label_all9.yaml` to each command. CFG defaults to **1.5**. Model weights are not included; outputs are saved under the configured `output_root`.

## Evaluation

Download `hubert_ecg.py`, `config.json` and `model.safetensors` from [HuBERT-ECG Base](https://huggingface.co/Edoardo-Coppola/hubert-ecg-base), then set `eval.hubert_model_dir` in the dataset configuration.

After generation is complete:

```bash
python src/scripts/eval_generation_quality.py \
  --synthetic-root outputs/generation/generate/samples/sssd_arrays \
  --output outputs/generation/evaluation/samples_test.json
```

For CPSC2018, select its configuration and generated output directory. Evaluation computes ECG-FID and Coverage.
