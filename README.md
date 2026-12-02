# Predicting the Success of Machine-Learning Attacks on Sparse-Secret LWE — code & data

Code and raw results for the paper by Ashraf A. Mohamed (Cairo University / ElSewedy University of Technology): a Fourier–Fisher theory of ML attacks on sparse-secret LWE, plus the PEEL and CIRC attacks.

Requirements: python3, numpy, scipy, torch (CPU is fine), matplotlib, fpylll (+ cysignals).

| File | Content |
|---|---|
| `lwe.py` | data generation (synthetic reduced LWE) and attacks: LIN, LIN1, SIN, SCORE, PEEL, CIRC, MLP, TRF |
| `theory.py` | Stein/Fisher one-step theory, wrapped-normal score, success prediction, Fourier profile theory, PEEL prediction |
| `bkz_reduce.py` | real BKZ preprocessing (fpylll) |
| `exp_phase.py` + `exp_peel.py` | E1/E2 phase grid (n=64) -> `res_phase.json` |
| `exp_scaling.py` | E3 sample complexity vs n,h -> `res_scaling.json` |
| `exp_nn.py` | MLP / transformer baselines -> `res_nn.json` |
| `exp_bkz.py`, `exp_bkz_eval.py` | real BKZ data (n=80, q=3329) -> `bkz_n80_w*.pkl`, `res_bkz.json` |
| `exp_cruel.py` | secrets with k cruel bits -> `res_cruel.json` |
| `make_figures.py` | all figures |

Reproduce (order): `python3 exp_phase.py && python3 exp_peel.py && python3 exp_scaling.py && python3 exp_nn.py && python3 exp_bkz.py && python3 exp_bkz_eval.py && python3 exp_cruel.py && python3 make_figures.py`
Total CPU time on 2 cores: about 1 hour (the transformer baseline dominates).

## Second-revision additions
| File | Content |
|---|---|
| `stats.py` | Clopper–Pearson CIs, Brier score, calibration bins |
| `exp_phase2.py` | 100-trial calibration grid with CIs -> `res_phase2.json` |
| `exp_snr.py` | proper Monte-Carlo SNR (R=400) + bootstrap CIs, on-support variance -> `res_snr.json` |
| `exp_cruel2.py` | 100-trial cruel-bit study with CIs -> `res_cruel2.json` |
| `exp_ablation.py` | PEEL/CIRC ablations -> `res_ablation.json` |
| `attacks_ext.py` | STEP-LIN, PEEL ablation variants, ternary data + signed attacks |
| `exp_ternary.py` | sparse ternary secrets -> `res_ternary.json` |
| `exp_depend.py` | distance correlation, factorization check, block bootstrap -> `res_depend.json` |
| `exp_cost.py` | end-to-end cost accounting -> `res_cost.json` |
| `exp_bkz_ci.py` | BKZ Table-5 rows, 50 trials + CIs -> `res_bkz_ci.json` |
| `exp_scaling_ci.py`, `exp_scaling_ci256.py` | m* with bootstrap CIs -> `res_scaling_ci*.json` |
| `test_identities.py` | automated tests of the central identities (`python3 -I test_identities.py`) |

Environment: Python 3.11, numpy, scipy, scikit-learn, torch (CPU), matplotlib, fpylll (+cysignals).
All experiments use fixed per-trial seeds; raw result JSONs are committed.

## GPU common-budget comparison (MC10) and larger dimensions (MC11)
| File | Content |
|---|---|
| `kaggle_experiments.ipynb` | resumable Kaggle GPU notebook: common-budget neural vs classical, larger n, ternary |
| `mc10_n80_w*_h*.json` | MC10 results: SCORE/STEP-LIN/PEEL/CIRC/MLP/transformer at a matched 120s GPU budget |
| `res_mc11_large.json` | synthetic reduced LWE at n=512,1024 with theory prediction |
| `res_mc11_tern128.json` | ternary secrets at n=128 |
