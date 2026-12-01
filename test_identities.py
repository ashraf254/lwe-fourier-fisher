"""Automated tests for the central mathematical identities (run: python3 -I test_identities.py).
Covers Theorem 1 (Stein signal/variance), Corollary 2 (LIN/SIN moments), Theorem 3 (Fisher
optimality), Corollary 4 (6/pi^2), Theorem 6 (Fourier factorization), and the discrete
uniform values phi=0, psi=1/(2 sin(pi/q))."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from lwe import reduced_lwe, center
from theory import moments, snr, wrapped_density
q, n, h, se = 3329, 64, 6, 3.0
th = 2 * np.pi / q
rng = np.random.default_rng(0)
tol = 0.04


def approx(a, b, t=tol, msg=""):
    rel = abs(a - b) / (abs(b) + 1e-12)
    assert rel < t, f"FAIL {msg}: {a:.5f} vs {b:.5f} (rel {rel:.3f})"
    print(f"  ok {msg}: {a:.5f} ~ {b:.5f}")


print("Theorem 1 (Stein): E[sin-stat on support]/sigma_a^2 = exp(-2pi^2 rho^2)")
for sa in [300, 500]:
    sz = np.sqrt(h * sa ** 2 + se ** 2); s = np.zeros(n, np.int64); s[:h] = 1
    v = []
    for t in range(200):
        A, b, _ = reduced_lwe(n, q, h, 20000, sa, se, np.random.default_rng(t), s=s)
        v.append((A.astype(float).T @ ((q / (2 * np.pi)) * np.sin(th * b)) / 20000)[:h] / sa ** 2)
    approx(np.mean(v), np.exp(-2 * np.pi ** 2 * (sz / q) ** 2), msg=f"E[g'] sa={sa}")

print("Corollary 2: SIN E[g']=exp(-2pi^2rho^2), and 6/pi^2 asymptotic ratio")
for sa in [400]:
    sz = np.sqrt(h * sa ** 2 + se ** 2)
    a_sin, _ = moments(q, sz)["SIN"]; approx(a_sin, np.exp(-2 * np.pi ** 2 * (sz / q) ** 2), msg="SIN E[g']")

print("Corollary 4: LIN/SCORE SNR ratio -> 6/pi^2 as rho grows")
sz = np.sqrt(h * 900 ** 2 + se ** 2)
ratio = snr("LIN", 1, 900, q, sz) / snr("SCORE", 1, 900, q, sz)
approx(ratio, 6 / np.pi ** 2, t=0.08, msg="LIN/SCORE -> 6/pi^2")

print("Theorem 3 (Fisher optimality): SCORE SNR >= SIN SNR >= LIN SNR")
for sa in [300, 500, 700]:
    sz = np.sqrt(h * sa ** 2 + se ** 2)
    sc = snr("SCORE", 1, sa, q, sz); si = snr("SIN", 1, sa, q, sz); li = snr("LIN", 1, sa, q, sz)
    assert sc >= si - 1e-9 >= -1 and si >= li - 1e-9, f"FAIL ordering sa={sa}: {sc:.3f},{si:.3f},{li:.3f}"
    print(f"  ok sa={sa}: SCORE {sc:.4f} >= SIN {si:.4f} >= LIN {li:.4f}")

print("Discrete uniform: phi=0 exactly, psi=1/(2 sin(pi/q))")
a = np.arange(-(q // 2), q // 2 + 1)
approx(np.mean(np.cos(th * a)) + 1, 1.0, t=1e-6, msg="phi_uniform=0")
approx(np.mean(a * np.sin(th * a)), 1 / (2 * np.sin(np.pi / q)), msg="psi_uniform")

print("Theorem 6 (Fourier factorization): E[a_i sin(theta b)] = psi_i prod phi_j phi_e")
sa = 500; sz = np.sqrt(h * sa ** 2 + se ** 2)
s = np.zeros(n, np.int64); S = np.arange(h); s[S] = 1
lhs = []
for t in range(200):
    A, b, _ = reduced_lwe(n, q, h, 20000, sa, se, np.random.default_rng(t), s=s)
    lhs.append(np.mean(A[:, 0] * np.sin(th * b)))
phi = np.exp(-sa ** 2 * th ** 2 / 2); psi = sa ** 2 * th * phi; phi_e = np.exp(-se ** 2 * th ** 2 / 2)
rhs = psi * phi ** (h - 1) * phi_e
approx(np.mean(lhs), rhs, t=0.06, msg="Fourier factorization i=0")

print("\nALL IDENTITY TESTS PASSED")
