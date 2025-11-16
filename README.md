# Event Noise Forecasting using Class-Based Directivity Patterns for Sound Reinforcement Systems



## Abstract

Small-scale outdoor music events contribute significantly to cultural participation in urban contexts but increasingly face conflicts with residents and regulatory frameworks. This work addresses the need for reliable yet accessible forecasting tools for non-expert organizers by combining multiple methodological steps:
- a survey of Berlin-based organizers (N=71) documenting both the use of noise mitigation practices and typical sound reinforcement systems setups,
- the derivation of an empirical sound reinforcement system classification via latent via nsupervised machine learning (LCA), and 
- the construction of class-based far-field directivity patterns, which are integrated as the directional source term into standard-compliant (ISO 9613-2) noise forecasts.

Validation at real events was carried out with simultaneous directivity attenuation measurements, yielding estimations errors of 1.9 ± 1.4dB(A) bzw. 2.3 ± 1.7dB(C).
Findings demonstrate that class-based source models provide a practical and robust foundation for early-stage planning and permitting of small-scale open-air events,
while limitations remain regarding rare edge cases and specific sub-array tunings not covered in the sample.

**Keywords:** sound reinforcement, latent class analysis, far-field directivity, ISO 9613-2, outdoor events, environmental noise, forecasting

 *For details, please refer to the paper.*

## Workflow Overview

The repository mirrors the full workflow of the thesis: from survey data to sound reinforcement system classes, class-based directivity patterns, and validation at real events.

### 1. Latent Class Analysis of sound reinforcement system Configurations

The first step is a categorical latent class analysis on indicators of sound reinfocrements systems collected in the survey.

<img src="figures/c5_nominal_ind.png" width="50%">

*Figure 1 – Nominal indicators (reference speaker family, rotation, configuration of second pair and subs) by latent sound reinforcement system classes.*


<img src="figures/c5_ordinal_ind.png" width="50%">

*Figure 2 – Ordinal indicators (suspension height, left–right spacing, subwoofer count) by latent sound reinforcement system classes.*

Together these figures define the five sound reinforcement system types used throughout the repository:

- **Basic 2.1**
- **Broad-Range 2.2**
- **Center-Cluster Stack**
- **Directional 2.2**
- **Semi-Pro Line Arrays**

### 2. Class-Based Far-Field Directivity Patterns

For each class, a representative sound reinforcement system layout is then CDPS-simulated and collapsed into a single class-based far-field directivity pattern.

<img src="figures/system_types.png" width="35%">

*Figure 3 – Visualisation of sound reinforcement system classes during modeling stage*

<img src="figures/Dir_semi-pro.png" width="35%">

*Figure 4 – Horizontal and vertical polar cuts (63–8000 Hz) of the class-based far-field patterns for a sound reinforcement system classes. These patterns are used as the directional source term \(D_C\) in ISO 9613-2 forecasts.*

### 3. Validation at Real Events

Class-based forecasts are validated at real small-scale open-air events. FOH measurements are used to calibrate source power, and off-axis receivers probe the immission field.

<img src="figures/pred_err_reg_offaxis.png" width="35%">

*Figure 5 – Absolute prediction error \(|\Delta L|\) for A- and C-weighted equivalent levels over off-axis receiver angle. Shaded area marks the ±3 dB tolerance usually assumed for ISO 9613-2; regression lines illustrate the weak dependence of error on receiver angle.*

Overall mean absolute errors across all classes are:

- **MAE ≈ 1.8 ± 1.3 dB(A)**
- **MAE ≈ 2.5 ± 2.1 dB(C)**

which is within the expected uncertainty band of standard-compliant outdoor sound-propagation estimates.

The full, chronological analysis is provided in: **`REPRODUCIBLE_WORKFLOW.ipynb`** (use the **`class-directivity`** kernel)



## Quickstart

**Requires:** Python **3.10.11**

### Setup Environment

##### Windows (PowerShell)

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
```

##### macOS/Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
```

##### Installing packages

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Download the Data

All analysis-ready data (survey exports, speaker features, LCA inputs/outputs, directivity maps, validation measurements, tables, and final figures) is provided as an archive.

1. Download the archive from:  
   [https://kdrive.infomaniak.com/app/share/1908356/480c4fbf-b7b2-4616-9b0c-808e519b6e13](https://kdrive.infomaniak.com/app/share/1908356/480c4fbf-b7b2-4616-9b0c-808e519b6e13)

2. Extract the contents into the repository root so that the folder structure looks like:

   ```text
   <repo-root>/
   ├─ data/
   │  ├─ descriptive_stats/
   │  ├─ directivity_patterns/
   │  ├─ lca/
   │  ├─ speaker_features/
   │  ├─ survey/
   │  └─ validation/
   └─ ...
   
## Running the LCA Models (Mplus via R)

**Requirement:** Mplus **Version 8.4** available on the system.

```bash
Rscript R/install_MPlusEnv.R
```

Run LCA estimation
```
Rscript R/LCA_SRS_Config.R <nclasses> <starts> <models> <cores>
```

Example used in the study:
```
Rscript R/LCA_SRS_Config.R 10 16384 1 12
```

Indicator variables can be adjusted in `R/LCA_SRS_Config.R`. Outputs (fit indices, BCH auxiliary tables, preprocessed inputs) are saved under `data/lca/`.

---

## Repository Structure

```
class_based_directivity/           # Python modules
├─ acoustics/                      # Directivity & ISO9613-2 propagation helpers; plotting utilities
├─ descriptives/                   # Analyse survey items regarding usage of noise-mitigation practices
├─ lca/                            # Interpreation of Latent Class Analysis Outcome
├─ preprocessing/                  # Survey & speaker-feature processing
└─ validation/                     # Measurement handling and comparisons

data/                              # All analysis data
├─ descriptive_stats/              # Tables shown in the paper
├─ directivity_patterns/           # Raw SPL maps + computed class patterns + ArrayCalc source-files
├─ lca/                            # Mplus/easyLCA outputs (fit, BCH, inputs)
├─ speaker_features/               # Tech features & reference-model assignment
├─ survey/                         # LimeSurvey + on-site raw data
└─ validation/                     # FOH logs, off-axis points, meta, 3rd-octave spectra

figures/                           # Final figures for paper (plus extras)

R/
├─ easylca/                        # MplusAutomation wrappers
├─ install_MPlusEnv.R              # R environment + Mplus setup
└─ LCA_SRS_Config.R                # Main LCA runner

ra_event_fetcher/                  # Resident Advisor event fetcher (for identifying collectives during survey stage)
├─ data/
│  ├─ event_scores/
│  ├─ organizer_scores/
│  └─ ra_dayparties_0325_0725.csv
├─ open_aor_event_scoring.py
└─ ra_event_fetcher.py             # GraphQL accessor

REPRODUCIBLE_WORKFLOW.ipynb        # Master notebook with reproducible workflow
```

---

## Reproducibility

- LCA random starts/seeds are controlled in the R scripts; retain run logs for exact replication.

---

## License

See **`LICENSE`** for licensing terms.
