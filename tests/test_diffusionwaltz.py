import random
import unittest
from fractions import Fraction as F

from diffusionwaltz.core import (
    acceptance_rate, alpha_conditional, alpha_full, alpha_likelihood,
    bit_noise, bit_prior, bit_states, chain_kernel, conditional_proposal,
    detailed_balance_error, esjd, exact_denoiser, hamming2_factory,
    mix_kernel, mh_transition, normalize, posterior, proposal,
    random_rational_kernel, random_rational_prior, stationary,
    temperature_denoiser, tv, tv_after, uniform_denoiser, width_kernel,
)


class TestExactness(unittest.TestCase):
    def setUp(self):
        self.rng = random.Random(7)

    def test_proposal_pi_reversible_census(self):
        for _ in range(30):
            n = self.rng.choice([3, 4, 5, 6])
            pi = random_rational_prior(self.rng, n)
            N = random_rational_kernel(self.rng, n)
            Q = proposal(N, exact_denoiser(pi, N))
            for x in range(n):
                self.assertEqual(sum(Q[x]), 1)
                for y in range(n):
                    self.assertEqual(pi[x] * Q[x][y], pi[y] * Q[y][x])

    def test_acceptance_only_likelihood_exact_db(self):
        for _ in range(30):
            n = self.rng.choice([3, 4, 5, 6])
            pi = random_rational_prior(self.rng, n)
            N = random_rational_kernel(self.rng, n)
            L = [F(self.rng.randint(0, 6), self.rng.randint(1, 3))
                 for _ in range(n)]
            if all(l == 0 for l in L):
                L[0] = F(1)
            Q = proposal(N, exact_denoiser(pi, N))
            P = mh_transition(Q, alpha_likelihood(L))
            self.assertEqual(detailed_balance_error(P, posterior(pi, L)), 0)

    def test_stationary_is_posterior(self):
        n = 5
        pi = random_rational_prior(self.rng, n)
        N = random_rational_kernel(self.rng, n)
        L = [F(self.rng.randint(1, 6)) for _ in range(n)]
        Q = proposal(N, exact_denoiser(pi, N))
        P = mh_transition(Q, alpha_likelihood(L))
        self.assertEqual(stationary(P), posterior(pi, L))

    def test_wrong_prior_denoiser_samples_wrong_posterior(self):
        n = 5
        pi = random_rational_prior(self.rng, n)
        pip = random_rational_prior(self.rng, n)
        N = random_rational_kernel(self.rng, n)
        L = [F(self.rng.randint(1, 6)) for _ in range(n)]
        Q = proposal(N, exact_denoiser(pip, N))
        P = mh_transition(Q, alpha_likelihood(L))
        self.assertEqual(stationary(P), posterior(pip, L))
        self.assertGreater(tv(posterior(pip, L), posterior(pi, L)), 0)

    def test_imperfect_denoiser_bias_and_full_mh_fix(self):
        n = 5
        pi = random_rational_prior(self.rng, n)
        N = random_rational_kernel(self.rng, n)
        L = [F(self.rng.randint(1, 6)) for _ in range(n)]
        w = posterior(pi, L)
        biases = []
        for delta in [F(1, 20), F(1, 10), F(1, 4), F(1, 2)]:
            D = mix_kernel(exact_denoiser(pi, N), uniform_denoiser(n), delta)
            Q = proposal(N, D)
            mu = stationary(mh_transition(Q, alpha_likelihood(L)))
            biases.append(tv(mu, w))
            mu_full = stationary(mh_transition(Q, alpha_full(Q, w)))
            self.assertEqual(mu_full, w)
        self.assertTrue(all(b > 0 for b in biases))
        self.assertEqual(biases, sorted(biases))

    def test_temperature_denoiser_bias_grows(self):
        n = 5
        pi = random_rational_prior(self.rng, n)
        N = random_rational_kernel(self.rng, n)
        L = [F(self.rng.randint(1, 6)) for _ in range(n)]
        w = posterior(pi, L)
        D = exact_denoiser(pi, N)
        biases = [tv(stationary(mh_transition(
            proposal(N, temperature_denoiser(D, power)),
            alpha_likelihood(L))), w) for power in (1, 2, 3)]
        self.assertEqual(biases[0], 0)
        self.assertLess(biases[1], biases[2])


class TestConditionalNoising(unittest.TestCase):
    def setUp(self):
        self.d = 4
        self.pi = bit_prior(self.d, F(1, 3))
        self.states = bit_states(self.d)
        self.L = [F(8) if (sum(s) >= 3 and s[0] == 1)
                  else (F(2) if sum(s) >= 2 else F(1, 4))
                  for s in self.states]
        self.w = posterior(self.pi, self.L)
        self.N = bit_noise(self.d, F(1, 5))
        self.D = exact_denoiser(self.pi, self.N)

    def test_conditional_exact_with_A_correction(self):
        for beta in (0, 1, 2, 3):
            a = [l ** beta for l in self.L]
            Q, A = conditional_proposal(self.N, self.D, a)
            P = mh_transition(Q, alpha_conditional(self.L, A))
            self.assertEqual(detailed_balance_error(P, self.w), 0)
            self.assertEqual(stationary(P), self.w)

    def test_forgetting_A_correction_biases(self):
        a = [l ** 2 for l in self.L]
        Q, A = conditional_proposal(self.N, self.D, a)
        mu = stationary(mh_transition(Q, alpha_likelihood(self.L)))
        self.assertGreater(tv(mu, self.w), F(1, 10))

    def test_conditional_improves_acceptance_and_esjd(self):
        Q0 = proposal(self.N, self.D)
        al0 = alpha_likelihood(self.L)
        acc0 = acceptance_rate(self.w, Q0, al0)
        esjd0 = esjd(self.w, mh_transition(Q0, al0),
                     hamming2_factory(self.states))
        a = [l ** 2 for l in self.L]
        Q, A = conditional_proposal(self.N, self.D, a)
        al = alpha_conditional(self.L, A)
        self.assertGreater(acceptance_rate(self.w, Q, al), acc0)
        self.assertGreater(
            esjd(self.w, mh_transition(Q, al),
                 hamming2_factory(self.states)), esjd0)

    def test_mismatched_conditional_still_exact(self):
        a = [F(1) / l ** 2 for l in self.L]  # nghieng nguoc quan sat
        Q, A = conditional_proposal(self.N, self.D, a)
        P = mh_transition(Q, alpha_conditional(self.L, A))
        self.assertEqual(detailed_balance_error(P, self.w), 0)

    def test_conditional_wrong_prior_still_wrong_posterior(self):
        rng = random.Random(3)
        n = 5
        pip = random_rational_prior(rng, n)
        N = random_rational_kernel(rng, n)
        L = [F(rng.randint(1, 6)) for _ in range(n)]
        Q, A = conditional_proposal(N, exact_denoiser(pip, N),
                                    [l ** 2 for l in L])
        P = mh_transition(Q, alpha_conditional(L, A))
        self.assertEqual(stationary(P), posterior(pip, L))


class TestNoiseLevelAndSupport(unittest.TestCase):
    def test_eps_half_is_independent_prior_sampler(self):
        pi = bit_prior(3, F(1, 3))
        Q = proposal(bit_noise(3, F(1, 2)), exact_denoiser(pi, bit_noise(3, F(1, 2))))
        for row in Q:
            self.assertEqual(row, pi)

    def test_eps_zero_is_identity(self):
        pi = bit_prior(3, F(1, 3))
        N = bit_noise(3, F(0))
        Q = proposal(N, exact_denoiser(pi, N))
        for x in range(len(pi)):
            for y in range(len(pi)):
                self.assertEqual(Q[x][y], F(1) if x == y else F(0))

    def test_local_noise_cannot_cross_separated_clusters(self):
        n = 9
        pi = normalize([F(1)] * n)
        L = [F(1) if x in (1, 2, 6, 7) else F(0) for x in range(n)]
        N = chain_kernel(n, F(1, 2))
        Q = proposal(N, exact_denoiser(pi, N))
        P = mh_transition(Q, alpha_likelihood(L))
        self.assertEqual(P[2][6] + P[2][7], 0)
        # kernel rong hon thi qua duoc va van exact
        Nw = width_kernel(n, F(1, 2))
        Qw = proposal(Nw, exact_denoiser(pi, Nw))
        Pw = mh_transition(Qw, alpha_likelihood(L))
        self.assertGreater(Pw[2][6] + Pw[2][7], 0)
        self.assertEqual(detailed_balance_error(Pw, posterior(pi, L)), 0)

    def test_hard_constraint_acceptance_grows_with_eps(self):
        d = 4
        pi = bit_prior(d, F(1, 3))
        states = bit_states(d)
        L = [F(1) if sum(s) == 2 else F(0) for s in states]
        w = posterior(pi, L)
        accs = []
        for eps in (F(1, 10), F(1, 4), F(1, 2)):
            N = bit_noise(d, eps)
            Q = proposal(N, exact_denoiser(pi, N))
            accs.append(acceptance_rate(w, Q, alpha_likelihood(L)))
        self.assertEqual(accs, sorted(accs))

    def test_tv_after_decreases_eventually(self):
        d = 3
        pi = bit_prior(d, F(1, 3))
        states = bit_states(d)
        L = [F(4) ** sum(s) for s in states]
        w = posterior(pi, L)
        N = bit_noise(d, F(1, 5))
        Q = proposal(N, exact_denoiser(pi, N))
        P = mh_transition(Q, alpha_likelihood(L))
        tvs = tv_after(P, w, 0, 20)
        self.assertLess(tvs[-1], tvs[0])
        self.assertLess(tvs[-1], F(1, 20))


if __name__ == "__main__":
    unittest.main()
