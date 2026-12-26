"""Benchmark diffusionwaltz-lab: 10 bang, exact Fraction tru khi ghi float."""
import random
import sys
import time
from fractions import Fraction as F
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffusionwaltz.core import (  # noqa: E402
    acceptance_rate, alpha_conditional, alpha_full, alpha_likelihood,
    bit_noise, bit_prior, bit_states, chain_kernel, conditional_proposal,
    detailed_balance_error, esjd, exact_denoiser, hamming2_factory,
    mix_kernel, mh_transition, normalize, posterior, proposal,
    random_rational_kernel, random_rational_prior, stationary,
    temperature_denoiser, tv, uniform_denoiser, width_kernel,
)


def tv_curve_float(P, w, start, steps):
    n = len(P)
    Pf = [[float(P[x][y]) for y in range(n)] for x in range(n)]
    wf = [float(v) for v in w]
    v = [0.0] * n
    v[start] = 1.0
    out = []
    for _ in range(steps):
        v = [sum(v[x] * Pf[x][y] for x in range(n)) for y in range(n)]
        out.append(sum(abs(a - b) for a, b in zip(v, wf)) / 2)
    return out


def main():
    t0 = time.time()
    rng = random.Random(7)

    print("== 1. Census exact: denoiser Bayes nguoc => DB posterior = 0 ==")
    worst = F(0)
    for _ in range(30):
        n = rng.choice([3, 4, 5, 6])
        pi = random_rational_prior(rng, n)
        N = random_rational_kernel(rng, n)
        L = [F(rng.randint(0, 6), rng.randint(1, 3)) for _ in range(n)]
        if all(l == 0 for l in L):
            L[0] = F(1)
        Q = proposal(N, exact_denoiser(pi, N))
        P = mh_transition(Q, alpha_likelihood(L))
        worst = max(worst, detailed_balance_error(P, posterior(pi, L)))
    print(f"30 census n=3..6, loi detailed balance lon nhat = {worst} (exact)")

    print("\n== 2. Denoiser dung prior sai pi': dung dung posterior cua pi' ==")
    n = 5
    pi = random_rational_prior(rng, n)
    pip = random_rational_prior(rng, n)
    N = random_rational_kernel(rng, n)
    L = [F(rng.randint(1, 6)) for _ in range(n)]
    Q = proposal(N, exact_denoiser(pip, N))
    mu = stationary(mh_transition(Q, alpha_likelihood(L)))
    print(f"stationary == pi'L exact: {mu == posterior(pip, L)}; "
          f"TV toi posterior that = {float(tv(mu, posterior(pi, L))):.4f}")

    print("\n== 3. Denoiser tron nhieu delta: bias ngây tho vs MH day du ==")
    w = posterior(pi, L)
    for delta in [F(1, 20), F(1, 10), F(1, 4), F(1, 2)]:
        D = mix_kernel(exact_denoiser(pi, N), uniform_denoiser(n), delta)
        Q = proposal(N, D)
        bias = tv(stationary(mh_transition(Q, alpha_likelihood(L))), w)
        bias_full = tv(stationary(mh_transition(Q, alpha_full(Q, w))), w)
        print(f"delta={delta}: bias TV={float(bias):.4f} "
              f"(bias/delta={float(bias / delta):.3f}), MH day du TV={bias_full}")

    print("\n== 4. Denoiser temperature (luy thua): bias tang nhanh ==")
    D = exact_denoiser(pi, N)
    for power in (1, 2, 3, 4):
        Q = proposal(N, temperature_denoiser(D, power))
        bias = tv(stationary(mh_transition(Q, alpha_likelihood(L))), w)
        print(f"power={power}: bias TV={float(bias):.4f}")

    print("\n== 5. Muc nhieu eps (bit d=4): acceptance / ESJD / TV sau 20 buoc ==")
    d = 4
    pi4 = bit_prior(d, F(1, 3))
    states = bit_states(d)
    L4 = [F(8) if (sum(s) >= 3 and s[0] == 1)
          else (F(2) if sum(s) >= 2 else F(1, 4)) for s in states]
    w4 = posterior(pi4, L4)
    for eps in [F(1, 20), F(1, 10), F(1, 5), F(3, 10), F(1, 2)]:
        Nb = bit_noise(d, eps)
        Q = proposal(Nb, exact_denoiser(pi4, Nb))
        al = alpha_likelihood(L4)
        P = mh_transition(Q, al)
        curve = tv_curve_float(P, w4, 0, 20)
        print(f"eps={eps}: acc={float(acceptance_rate(w4, Q, al)):.4f} "
              f"ESJD={float(esjd(w4, P, hamming2_factory(states))):.3f} "
              f"TV5={curve[4]:.4f} TV20={curve[19]:.5f}")

    print("\n== 6. Conditional noising a(z)=L(z)^beta (eps=1/5): exact + nhanh hon ==")
    Nb = bit_noise(d, F(1, 5))
    Db = exact_denoiser(pi4, Nb)
    for beta in (0, 1, 2, 3, 4, 6):
        Q, A = conditional_proposal(Nb, Db, [l ** beta for l in L4])
        al = alpha_conditional(L4, A)
        P = mh_transition(Q, al)
        curve = tv_curve_float(P, w4, 0, 20)
        mu_naive = stationary(mh_transition(Q, alpha_likelihood(L4)))
        print(f"beta={beta}: DB={detailed_balance_error(P, w4)} "
              f"acc={float(acceptance_rate(w4, Q, al)):.4f} "
              f"ESJD={float(esjd(w4, P, hamming2_factory(states))):.3f} "
              f"TV20={curve[19]:.2e} | quen he so A: bias TV="
              f"{float(tv(mu_naive, w4)):.4f}")

    print("\n== 7. Conditional nghieng sai huong: van exact, chi cham hon ==")
    for name, a in [("dung L^2", [l ** 2 for l in L4]),
                    ("dao nguoc 1/L^2", [F(1) / l ** 2 for l in L4]),
                    ("hang so", [F(1)] * len(L4))]:
        Q, A = conditional_proposal(Nb, Db, a)
        al = alpha_conditional(L4, A)
        P = mh_transition(Q, al)
        print(f"{name}: DB={detailed_balance_error(P, w4)} "
              f"acc={float(acceptance_rate(w4, Q, al)):.4f} "
              f"ESJD={float(esjd(w4, P, hamming2_factory(states))):.3f}")

    print("\n== 8. Rang buoc cung L in {0,1}: cum tach roi va do rong nhieu ==")
    n9 = 9
    pi9 = normalize([F(1)] * n9)
    L9 = [F(1) if x in (1, 2, 6, 7) else F(0) for x in range(n9)]
    w9 = posterior(pi9, L9)
    Nc = chain_kernel(n9, F(1, 2))
    Pc = mh_transition(proposal(Nc, exact_denoiser(pi9, Nc)),
                       alpha_likelihood(L9))
    print(f"nhieu cuc bo +-1: P(2 -> cum phai) = {Pc[2][6] + Pc[2][7]} "
          f"(chuoi khong toi gian, exact nhung ket cum)")
    for base in [F(1, 16), F(1, 4), F(1, 2), F(1)]:
        Nw = width_kernel(n9, base)
        Q = proposal(Nw, exact_denoiser(pi9, Nw))
        P = mh_transition(Q, alpha_likelihood(L9))
        print(f"width base={base}: P(2 -> cum phai)="
              f"{float(P[2][6] + P[2][7]):.4f} "
              f"acc={float(acceptance_rate(w9, Q, alpha_likelihood(L9))):.4f} "
              f"DB={detailed_balance_error(P, w9)}")

    print("\n== 9. Prior hai mode tren duong thang: do rong nhieu quyet dinh tron ==")
    n11 = 11
    pi11 = normalize([F(8) if x in (1, 9)
                      else (F(2) if x in (0, 2, 8, 10) else F(1, 4))
                      for x in range(n11)])
    L11 = [F(16) if x >= 8 else F(1) for x in range(n11)]
    w11 = posterior(pi11, L11)
    for base in [F(1, 16), F(1, 4), F(1, 2), F(3, 4), F(1)]:
        Nw = width_kernel(n11, base)
        Q = proposal(Nw, exact_denoiser(pi11, Nw))
        al = alpha_likelihood(L11)
        P = mh_transition(Q, al)
        curve = tv_curve_float(P, w11, 1, 30)
        print(f"base={base}: acc={float(acceptance_rate(w11, Q, al)):.3f} "
              f"TV10={curve[9]:.4f} TV30={curve[29]:.5f}")

    print("\n== 10. Chieu d tang (L=4^sum bit): eps tot nhat theo ESJD + so RWM ==")
    for dd in (2, 3, 4, 5, 6):
        pid = bit_prior(dd, F(1, 2))
        st = bit_states(dd)
        Ld = [F(4) ** sum(s) for s in st]
        wd = posterior(pid, Ld)
        best = None
        for eps in [F(1, 20), F(1, 10), F(1, 5), F(3, 10), F(2, 5), F(1, 2)]:
            Nd = bit_noise(dd, eps)
            Q = proposal(Nd, exact_denoiser(pid, Nd))
            al = alpha_likelihood(Ld)
            e = esjd(wd, mh_transition(Q, al), hamming2_factory(st))
            if best is None or e > best[1]:
                best = (eps, e, acceptance_rate(wd, Q, al))
        print(f"d={dd}: eps tot nhat={best[0]} ESJD={float(best[1]):.3f} "
              f"acc={float(best[2]):.3f} (0 lan danh gia mat do prior)")
    # RWM lat 1 bit, can ti le pi (MH day du)
    nn = len(states)
    Qr = [[F(0)] * nn for _ in range(nn)]
    for i, s in enumerate(states):
        for k in range(d):
            t = list(s)
            t[k] ^= 1
            Qr[i][states.index(tuple(t))] += F(1, d)
    alr = alpha_full(Qr, w4)
    print(f"RWM lat 1 bit (d=4, can pi): acc="
          f"{float(acceptance_rate(w4, Qr, alr)):.4f} "
          f"ESJD={float(esjd(w4, mh_transition(Qr, alr), hamming2_factory(states))):.3f}")

    print(f"\nTong thoi gian: {time.time() - t0:.1f} giay")


if __name__ == "__main__":
    main()
