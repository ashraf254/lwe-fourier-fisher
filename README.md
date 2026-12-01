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
