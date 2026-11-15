# Aura: Calibration-Free EMG Challenge

Our work for the Kaggle competition
[vr-calibration-free-emg-challenge-pieeg](https://www.kaggle.com/competitions/vr-calibration-free-emg-challenge-pieeg).

Goal: build a gesture-recognition model for the PiEEG Aura 8-channel wrist sEMG band
(250 Hz) that generalizes to **unseen users without calibration**.

## Layout
```
data/raw/        competition files (git-ignored)
data/processed/  cached features / windows (git-ignored)
src/             reusable code (loading, CV, features, models)
third_party/     vendored external code (AuraNet, MIT)
notebooks/       exploration & Kaggle notebooks
experiments/     experiment configs + results log
models/          trained weights (git-ignored)
submissions/     submission files (CSVs git-ignored)
```

## Setup
1. Create the environment (Python 3.12, all packages pinned):
   ```bash
   conda env create -f environment.yml
   conda activate aura
   ```
   Python packages live in `requirements.txt` (pulled in by `environment.yml`);
   conda-only deps (e.g. `llvm-openmp`) live in `environment.yml`.
   After changing either file, update the env with
   `conda env update -f environment.yml --prune`.
2. Put `KAGGLE_API_TOKEN=...` in `.env` (git-ignored).
3. `set -a; source .env; set +a`
4. `kaggle competitions download -c $KAGGLE_COMPETITION -p data/raw && cd data/raw && unzip '*.zip' && rm *.zip`
5. `python -I src/convert.py` (xlsx → `data/processed/*.parquet`)

## External data (pretraining, exp011+)
Only public datasets whose license allows commercial use. Competition rules require a public
disclosure (source, version, license) in the competition discussion before the deadline if they
are used in the final solution.

| Dataset / model | Version / DOI | License | Content |
|---|---|---|---|
| EMG-EPN-612 | Zenodo record 4421500, v2.1, [10.5281/zenodo.4421500](https://doi.org/10.5281/zenodo.4421500) | CC BY 4.0 | 612 people, Myo armband (8 ch, forearm, 200 Hz), rest / fist / open / pinch / wave-in / wave-out |
| GRABMyo | PhysioNet v1.1.0, [10.13026/89dm-f662](https://doi.org/10.13026/89dm-f662) | CC BY 4.0 | 43 people × 3 days, 2048 Hz, forearm (8 bipolar) + wrist (6 bipolar) rings, 17 gestures |
| AuraNet (architecture only) | Hugging Face [pieeg/Aura_Net](https://huggingface.co/pieeg/Aura_Net), commit [`811ddf6`](https://huggingface.co/pieeg/Aura_Net/tree/811ddf684c7b5d77dff69b9af7c8e337f0aaacec) (2026-10-29) | MIT | Host baseline CNN for this competition; no trained weights published. Vendored in `third_party/aura_net/`, extended in `src/auranet.py` (exp032–034) |

Download (≈ 15 GB; only the EPN JSON signal files are extracted, not the participant photos):
```bash
mkdir -p data/external/epn612 data/external/grabmyo
curl -L -o data/external/epn612/EMG-EPN612_Dataset.zip "https://zenodo.org/records/4421500/files/EMG-EPN612%20Dataset.zip?download=1"
curl -L -o data/external/grabmyo/grabmyo-1.1.0.zip "https://physionet.org/content/grabmyo/get-zip/1.1.0/"
(cd data/external/epn612 && unzip -q EMG-EPN612_Dataset.zip "*.json")
(cd data/external/grabmyo && unzip -q grabmyo-1.1.0.zip)
```
`src/external.py` converts both to our window format (1.4 s, 250 Hz, 8 channels, same preprocessing).

## Experiment log
| ID | Description | CV | Public LB | Notes |
|----|-------------|----|-----------|-------|
| exp000 | Feature-group probe (LightGBM, ~100 feats): EMG-band / low-freq / IMU / all, ± session-norm | 0.571 / **0.596** (sess-norm) | – | EMG band carries most info; rest & pinch hardest |
| exp001 | Adversarial validation: where in each segment were test windows cut? | – | – | Not onset (AUC 0.79); middle/late "hold" r≈0.5–0.8 matches (AUC≈0.5) |
| exp002 | LightGBM 158 feats, test-like CV (1 window/segment @ r=0.6, ~50% rest), session-norm | **0.575** | **0.715** | pinch↔rest main confusion; hold-only training ≈ same (0.572) |
| exp003 | Why LB > CV? Per-session F1 + session-identification | – | – | Session F1 0.12–0.85; ~20 likely people (pairs like 1↔12); test files match train sessions (→ test people overlap train). Sessions with a train "twin": F1 0.645 vs 0.498 |
| nb02 | LightGBM 158 feats, session-norm, 147 trees; new fold schemes (13 people, `src/folds.py`) | session **0.587** / person 0.436 / plain GKF 0.526 | – | Session CV (known people) is the LB proxy; person CV ≈ brand-new users |
| exp004 | CNN (EMGNet, MPS) sweep: base / wider / rotation aug / epochs / regularization | best balance: F=128 → session 0.567 / person 0.408 | – | ≈ LightGBM alone; band rotation hurts session CV; ~1 min per 7-fold CV on MPS |
| nb03 | CNN (EMGNet F=128, 40 ep, MPS) + blend with nb02 LightGBM (w_cnn=0.45) | CNN 0.567 / 0.408 → **blend 0.617 / 0.468** (session / person) | 0.709 | Models agree on only 61% → blend +0.03 on both CVs. `submissions/nb03_ensemble.csv` |
| exp005 | LB-noise simulation + protocol-aware decoding (Sinkhorn / Hungarian per session) | ens+Sinkhorn **0.638 / 0.483** | – | LB diff sd ≈ 0.03–0.04 → −0.005 is noise. Protocol decoding helps all models (CNN +0.05) |
| exp006 | Train/test overlap check (EMG-difference fingerprints) | – | – | 60 test actions (file 3) are slices of a train session → to be **reported privately** to the host (rules). Detection only: no test labels looked up (label-derived analysis removed 2026-11-07); nothing used by any model |
| nb04 | Reading the LB: noise simulation, overlap check, protocol decoding. Final: ensemble + **Hungarian** per test file (k = ceil(n/10)) | **0.624 / 0.476** (decoders within ±0.01 in CV; only Hungarian makes test counts follow the protocol) | **0.744** | `submissions/nb04_ens_protocol.csv`. Sinkhorn matches expected, not argmax, counts (worse on test) |
| exp007 | Jump candidates: Riemannian re-centred multi-band covariances, rest-relative features, transductive label propagation (+ drift diagnostic) | LGBM+Riemann **0.659 / 0.511** (from 0.570 / 0.421); +CNN +Hungarian **0.673 / 0.539** | – | Riemannian re-centring = +0.09 on both CVs. Rest-relative: no gain. Propagation: no gain + rests identifiable by recording time (0.41 vs 0.20) → drift risk, dropped |
| nb05 | **Multi-band covariance features in tangent space** (`src/riemann.py`): global view + per-session re-centred view, + 158 session-norm feats → LightGBM; blend CNN (w=0.2); Hungarian batch layer | **0.711 / 0.562** argmax; session Hungarian **0.715** (nb04 recipe: 0.624 / 0.468) | **0.682** ↓ | +0.13 on both CVs vs baseline. Live mode: 3 unlabeled windows → person 0.524; 24 → 0.550 (= full batch); no warm-up per-window model 0.486 |
| exp008 | Why did nb05 drop on the LB? Label-free diagnostics: adversarial validation per feature block, per-recording stats, mains peaks, prediction counts | – | – | Test files 3 & 5 are **60 Hz** mains (+ 120 Hz), file 2 has the strongest 50 Hz in the data; nb05's covariance sub-bands had **no notch**. LB simulation from CV: the drop has p ≈ 0.003 → not noise |
| exp009 | **Stress tests** inside CV: two recordings normalised as one file, other window positions, unseen mains environment; 7 recipes incl. 50+60 Hz-notched versions | notched Fn+TG+TS: session **0.709** / person **0.587** (Hungarian) | – | nb05 beats nb04 under every stress (merged: 0.570 vs 0.412). Unseen mains environment breaks *every* recipe (≈0.2–0.27). Notch: person +0.026, 60 Hz sessions +0.06 |
| exp010 | CNN retrained on mains-notched input (same config as nb03) | CNN 0.575 / 0.431 (nb03: 0.567 / 0.408) | – | `data/processed/oof/cnn_notched.npz`, ~4 min on MPS |
| nb06 | **When the LB disagrees with CV**: noise simulation, adversarial check per file, mains spectra + filter hole, `notch_mains` fix, stress tests, CNN-as-independent-judge; notched covariance LightGBM + notched CNN + Hungarian | session **0.726** / person **0.585** | **0.777** ↑ | `submissions/nb06_notched_ens_protocol.csv` |
| exp011 | **External pretraining**: CNN EMG encoder pretrained (supervised, one output block per dataset) on EMG-EPN-612 + GRABMyo (655 people, 352k windows, CC BY 4.0), then fine-tuned / frozen on ours | CNN: scratch 0.575 / 0.431 → fine-tuned **0.617** / 0.460, frozen 0.534 / **0.476**; ensemble person CV 0.585 → **0.613** | – | Held-out external people: EPN-612 95% (6 cl.). Modest gain, as in Raftery & Farina 2026; frozen features generalise across people best |
| exp012 | Amplifying exp011: **LP-FT** (frozen → unlock, lr 1e-3) and **AdaBN** (per-person BatchNorm stats) | LP-FT CNN **0.627** / 0.472; AdaBN −0.05…−0.10 everywhere | – | Best ensemble member: frozen encoder (mean of 4 CV scores 0.654 → 0.669). AdaBN hurts because inputs are already session-scaled (negative result) |
| nb07 | **Pretraining on 655 strangers**: license landscape, harmonising external data, live pretraining (95% on held-out EPN people), scratch vs frozen vs LP-FT, AdaBN, ensemble | session **0.729** / person **0.613** (nb06: 0.726 / 0.585) | **0.783** | `submissions/nb07_pretrained_ens_protocol.csv`, 92% agreement with nb06 |
| exp013 | Per-file **EM** under protocol counts (re-estimate each person's class centres in a train-fold LDA space) + drift control (time trend from rest windows removed) | person 0.619 → **0.656** (drift-controlled 0.654); session 0.729 → 0.733 | – | Helps new people, not the LB proxy; gain is EMG, not drift. Batch-only, kept in reserve |
| exp014 | **Model zoo** on the 446 notched features: LDA, LR, kNN, SVM, ExtraTrees, MLP, regularised LGBM | ExtraTrees alone 0.715 / **0.739** (beats LGBM 0.694 / 0.709) | – | ET, SVM, kNN, MLP each add +0.012–0.016 to the nb07 ensemble; LDA/LR/regularised LGBM ≈ 0 |
| exp015 | Pretrained CNNs, 3 seeds each (frozen, LP-FT) | LP-FT 0.634 / 0.485, frozen 0.541 / 0.485 | – | seed averaging +0.007–0.013 |
| exp016 | Zoo tuning (ET, SVM, kNN, MLP configs) | best: ET max_features 0.1, SVM C1 PCA32, kNN k75 PCA32, MLP 512-128 | – | |
| exp017 | **Multi-family ensemble** (7 members): equal vs log-loss vs F1-search weights | equal: session **0.773** (Hung.), person 0.637 | – | Equal weights beat log-loss weights (which over-trust LGBM) |
| exp018 | Feature-view diversity (+10 members) + Caruana selection | ET on covariance only: **0.757** session Hung. (best single model) | – | All-17 equal dilutes (0.688 mean); Caruana doesn't transfer across CV schemes. **Ensemble B** = exp017 + ET cov + SVM cov: session **0.774** / person **0.651** |
| exp019 | Richer covariances: 8 narrow bands, time-lagged 16×16 | no gain (ET alone ≤ 4-band version) | – | 4 broad bands are the sweet spot |
| nb08 | **Error analysis and the model zoo**: confusion matrices, 4 failed pinch hypotheses, per-file EM, zoo, ensembling | ensemble B: session **0.774** / person **0.651** (nb07: 0.731 / 0.627) | **0.888** ↑ | `submissions/exp018_ensemble_B.csv` (30th → 11th) |
| exp020 | **Ceilings**: B's errors by protocol block + camera pinch value; classifier on the TRUE hand kinematics; model trained on the same session's true labels (±2 neighbours dropped against drift), blended with B | B 0.774 / 0.651 (Hung.); kinematics 0.787 / 0.770; same-session labels + B **0.810 / 0.782** | – | Known people (LB) nearly saturated; new people +0.13 headroom → per-person adaptation. Missed pinches were performed (optical pinch 0.55 vs 0.63): not label noise |
| exp021 | CNN input alignment: per-channel session scaling vs **Euclidean alignment** (He & Wu 2019), scratch CNN, 2 seeds | scaling 0.577 / 0.417 → **EA 0.623 / 0.476** (argmax) | – | Deep counterpart of the trees' covariance re-centring (`src/nn.euclidean_align`) |
| exp022 | **Self-training per file** (`src/adapt.py`): cross-fitted logistic regression on the file's own whitened PCA features, pseudo-labels from protocol decoding, 3 rounds; vs EM, transductive ET; 24-setting grid; label-free drift check; merged-file stress | on C: session 0.778 → **0.791**, person 0.663 → **0.693** (B: 0.774 → 0.785, 0.651 → 0.676) | – | Person gain > 0 in all 24 settings; not drift; hurts files holding two sessions → test file 3 keeps protocol decoding only. Batch step (disclose) |
| exp023 | EA everywhere: encoder **re-pretrained on aligned EPN-612 + GRABMyo**, then frozen / LP-FT / scratch members (3 seeds) | held-out external people: GRABMyo 0.435 → **0.521**, EPN 0.952 → 0.965; LP-FT CNN 0.634 / 0.485 → **0.673 / 0.548** | – | `models/pretrained/emgnet_ext_epn+grab_ea.pt`, `cnn_ea_*_3seeds.npz` (~22 min on MPS) |
| exp024 | **Ensemble C** = B + 3 aligned CNNs (12 members, equal weights; rule fixed in advance) | session 0.775 / **0.778**, person 0.646 / **0.663** (argmax / Hung.) | – | `submissions/exp024_ensemble_C.csv` (Hungarian only, 96% agreement with B) |
| exp025 | **Negative probes**: combination rules, person matching, rest sub-classes, RPA stretch, window-half dynamics, kinematics stacking, aliased mains, splitting merged recordings | all ≈ 0 or worse (best: +0.015 session-only) | – | Kept as findings; same-person recordings cannot be split without labels (median ARI 0.05) |
| nb09 | **Where is the headroom?** Ceilings, negative probes, self-training, Euclidean alignment, ensemble C | C + self-training: session **0.791** / person **0.693** (B: 0.774 / 0.651) | **0.902** ↑ | `submissions/exp022_C_selftrain.csv` (24 of 348 actions differ from B) |
| exp026 | **LB anatomy**: per-session F1 (known vs new person), LB − CV over all submissions, LB simulated from the people each test file matches (exp003), upper bound of the train-23 overlap (exp006) | live proxies (person CV): per window **0.646**, Hungarian 0.663, + self-training **0.693**; new-person pinch F1 0.37 | – | LB − CV is a stable offset (+0.090 ± 0.031, not a zoo effect). Matched-people simulation 0.813 honest; overlap adds ≤ +0.04 (perfect-memorisation bound); 0.902 is in the top 10% of simulated draws |
| exp029 | **Evidence, ceiling, negative probes** for the electrode-frame finding: recordings table (mains, gravity axis, IMU rate), transfer under the 16 turns / mirrors of the channel ring, frame known from the other half of a recording, re-referencing, spatial mains removal, hold-phase training, cross-site transfer | one ExtraTrees: session 0.736 → 0.771, person 0.611 → **0.716** when the frame is known | – | Band worn the other way round in 9 of 28 recordings; wrong channel order → chance; two hardware sites (60 Hz: IMU at half rate, ~7 dB quieter) that do not transfer (0.19–0.24). Probes C1–C3 all ≈ 0 or worse |
| exp027 | **Electrode-frame alignment** (`src/frames.py`): one orthogonal 8×8 matrix per recording brings its gesture patterns into a common frame. Train: generalised Procrustes with labels. New file: protocol-constrained Procrustes without labels, anchored on the pipeline's own labels, soft choice of 3 frames. 4 members in the common frame, fully nested CV | D = C + 4 aligned members + self-training: 0.785 / **0.721** (no anchor: 0.788 / 0.708). **E** = site rule (50 Hz: D; 60 Hz: 7 feature models): **0.807 / 0.726** | **0.847** ↓ | `submissions/exp027_E_frames.csv`. Batch step (disclose). 50 Hz: 0.847 → 0.857 / 0.718 → 0.757; on 60 Hz alignment and CNNs hurt → per-file rule from the mains line (`preprocess.mains_hz`) |
| exp028 | **CNNs in the common frame**: the same rotation applied to the whitened signal, frozen / LP-FT / scratch × 3 seeds, nested with exp027's frames | alone on new 50 Hz people: LP-FT 0.591 → **0.701**, scratch 0.516 → 0.663; pipeline **F** = E + aligned scratch CNN: **0.809 / 0.734** | – | Rule fixed in advance picks one member; replacing the unaligned CNNs is worse. `cnn_canonical_exp028.npz` (~21 min on MPS) |
| nb10 | **Who wears the band how?** Two hardware sites, bands worn both ways round, why whitening cannot fix a rotation, alignment with and without labels, nested CV, site rule, aligned CNNs, negative probes | pipeline F: session **0.809** / person **0.734** (C + self-training: 0.791 / 0.693) | **0.858** ↓ | `submissions/exp028_frames_cnn.csv` (21 of 348 actions differ from the LB 0.902 file; the 4 in file 2 cost the score, see exp031) |
| exp030 | **Pipeline G** = F without the 60 Hz member rule: 50 Hz files as F, 60 Hz files as the LB 0.902 file. Nothing retrained | session **0.801** / person **0.731** (50 Hz 0.861 / 0.768, 60 Hz as C: 0.627 / 0.622) | **0.858** (= F) | `submissions/exp030_G_frames_no_site_rule.csv`. Same score as F although 17 actions differ → the 60 Hz files are not in the public score; the drop comes from the 4 actions alignment changed in file 2 |
| exp031 | **What the public LB covers**: every public score fits R/(6·n_rest) + G/(6·n_gesture) only for file 2 + one 60-action file; F = G rules out file 5 | – | **0.90229** (as predicted) | Public = file 2 + file 1 or 4 (118 actions, both 50 Hz). Files 3 and 5 (60 Hz, 170 actions) are private only. Hedge `submissions/exp031_H_hedge_60hz_rule.csv`: LB 0.902 file on 50 Hz files + 60 Hz member rule on files 3, 5 |
| exp032 | **AuraNet ladder**: host baseline as published, then one change at a time (recipe, input, EA, pooling, log-power, width, IMU, pose head, frame jitter) | as published Hung. 0.462 / 0.347 → AuraNet+ (EA + log-power + 16×4 + IMU) **0.621 / 0.519** | – | Pose head and frame jitter dropped by the keep rule. Chosen config in `experiments/exp032_chosen.json` |
| exp033 | **Fine-tune AuraNet+**: pretrain trunk on EPN-612 + GRABMyo (CC BY 4.0), then scratch / frozen / LP-FT × 3 seeds | scratch **0.624 / 0.529**, frozen 0.608 / 0.526, LP-FT 0.601 / 0.527 (Hung.); EA CNN LP-FT still 0.696 / 0.562 | – | Held-out external people: EPN 94%, GRABMyo 44%. Pretraining does not beat scratch for this 18k-param trunk. `auranet_*_3seeds.npz` |
| exp034 | **AuraNet+ in the pipeline**, members chosen per mains site | C on 50 Hz + 7 features + AuraNet+ scratch on 60 Hz: session **0.801** / person **0.698** (C: 0.791 / 0.693) | **0.902** (predicted) | Public files unchanged vs C. `submissions/exp034_auranet.csv` differs in 19 actions (all 60 Hz) vs C, 4 vs hedge H |
| nb11 | **AuraNet**: the host's network, changed and combined with ours | pipeline of exp034: session **0.801** / person **0.698** | ? | `submissions/exp034_auranet.csv`. Two final selections: a 50 Hz-safe file (C or H) + exp034 as the private 60 Hz bet |
