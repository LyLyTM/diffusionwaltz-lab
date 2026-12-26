"""Diffusion Waltz tren khong gian trang thai huu han, so hoc exact Fraction.

Mo hinh hoa tu abstract arXiv:2612.40150 (chi doc abstract, khong tai lap
phuong phap/so lieu goc): prior pi tren X huu han, likelihood L >= 0,
posterior w(x) ti le pi(x) L(x). Proposal kieu SDEdit: lam nhieu
z ~ N(.|x) roi khu nhieu y ~ D(.|z), Q(y|x) = sum_z N(z|x) D(y|z),
sua bang Metropolis-Hastings.

Su that trung tam (kiem exact trong lab):
- Neu D la Bayes nguoc exact cua N duoi pi,
  D(y|z) = pi(y) N(z|y) / m(z), m(z) = sum_x pi(x) N(z|x),
  thi Q reversible theo pi: pi(x) Q(y|x) = pi(y) Q(x|y).
  Do do acceptance MH cho posterior rut gon alpha = min(1, L(y)/L(x)):
  mat do prior khong bao gio phai danh gia (tuong tu pCN).
- Neu D la Bayes nguoc exact duoi prior sai pi' thi Q reversible theo pi'
  va alpha ngây tho tren cho phan phoi dung dung ti le pi'(x) L(x):
  lay mau dung posterior cua prior sai.
- Conditional noising: nghieng z theo quan sat, z|x ti le N(z|x) a(z),
  giu D exact. Khi do pi(x) Q(y|x) / (pi(y) Q(x|y)) = A(y)/A(x) voi
  A(x) = sum_z N(z|x) a(z) (khong chua pi), nen
  alpha = min(1, L(y) A(x) / (L(x) A(y))) van exact va khong can pi.
"""
from fractions import Fraction
from itertools import product

F = Fraction


def normalize(v):
    s = sum(v)
    if s <= 0:
        raise ValueError("tong khong duong")
    return [x / s for x in v]


def posterior(pi, L):
    return normalize([p * l for p, l in zip(pi, L)])


def exact_denoiser(pi, N):
    """D[y][z] = pi(y) N(z|y) / m(z). N[x][z], tra D[y][z]."""
    n = len(pi)
    m = [sum(pi[x] * N[x][z] for x in range(n)) for z in range(n)]
    return [[(pi[y] * N[y][z] / m[z] if m[z] > 0 else F(0))
             for z in range(n)] for y in range(n)]


def proposal(N, D):
    """Q[x][y] = sum_z N[x][z] D[y][z]."""
    n = len(N)
    return [[sum(N[x][z] * D[y][z] for z in range(n))
             for y in range(n)] for x in range(n)]


def conditional_proposal(N, D, a):
    """z|x ti le N(z|x) a(z); tra (Q, A) voi A[x] = sum_z N[x][z] a[z]."""
    n = len(N)
    A = [sum(N[x][z] * a[z] for z in range(n)) for x in range(n)]
    Q = [[sum(N[x][z] * a[z] * D[y][z] for z in range(n)) / A[x]
          for y in range(n)] for x in range(n)]
    return Q, A


def mh_transition(Q, alpha):
    """P[x][y] = Q[x][y] alpha(x,y) (y != x), duong cheo giu phan con lai."""
    n = len(Q)
    P = [[F(0)] * n for _ in range(n)]
    for x in range(n):
        stay = F(1)
        for y in range(n):
            if y != x:
                P[x][y] = Q[x][y] * alpha(x, y)
                stay -= P[x][y]
        P[x][x] = stay
    return P


def alpha_likelihood(L):
    def alpha(x, y):
        if L[x] == 0:
            return F(1)
        return min(F(1), L[y] / L[x])
    return alpha


def alpha_conditional(L, A):
    def alpha(x, y):
        if L[x] == 0:
            return F(1)
        return min(F(1), L[y] * A[x] / (L[x] * A[y]))
    return alpha


def alpha_full(Q, w):
    """MH day du: can ti le w (tuc ca pi) va ti le Q nguoc."""
    def alpha(x, y):
        num = w[y] * Q[y][x]
        den = w[x] * Q[x][y]
        if den == 0:
            return F(1) if num > 0 else F(0)
        return min(F(1), num / den)
    return alpha


def detailed_balance_error(P, w):
    n = len(P)
    return max(abs(w[x] * P[x][y] - w[y] * P[y][x])
               for x in range(n) for y in range(n))


def stationary(P):
    """Giai mu P = mu, sum mu = 1, exact bang khu Gauss Fraction."""
    n = len(P)
    # he (P^T - I) mu = 0, thay hang cuoi bang sum = 1
    A = [[P[j][i] - (F(1) if i == j else F(0)) for j in range(n)]
         for i in range(n)]
    b = [F(0)] * n
    A[-1] = [F(1)] * n
    b[-1] = F(1)
    for col in range(n):
        piv = next((r for r in range(col, n) if A[r][col] != 0), None)
        if piv is None:
            raise ValueError("he suy bien: chuoi khong co dung duy nhat")
        A[col], A[piv] = A[piv], A[col]
        b[col], b[piv] = b[piv], b[col]
        pv = A[col][col]
        A[col] = [v / pv for v in A[col]]
        b[col] /= pv
        for r in range(n):
            if r != col and A[r][col] != 0:
                f = A[r][col]
                A[r] = [v - f * u for v, u in zip(A[r], A[col])]
                b[r] -= f * b[col]
    return b


def tv(p, q):
    return sum(abs(a - b) for a, b in zip(p, q)) / 2


def matvec(v, P):
    n = len(P)
    return [sum(v[x] * P[x][y] for x in range(n)) for y in range(n)]


def tv_after(P, w, start, steps):
    v = [F(0)] * len(P)
    v[start] = F(1)
    out = []
    for _ in range(steps):
        v = matvec(v, P)
        out.append(tv(v, w))
    return out


def acceptance_rate(w, Q, alpha):
    n = len(Q)
    return sum(w[x] * Q[x][y] * alpha(x, y)
               for x in range(n) for y in range(n) if y != x)


def esjd(w, P, dist2):
    """Expected squared jumping distance duoi phan phoi dung w."""
    n = len(P)
    return sum(w[x] * P[x][y] * dist2(x, y)
               for x in range(n) for y in range(n))


def mix_kernel(D, E, delta):
    """D_delta = (1-delta) D + delta E (denoiser khong hoan hao)."""
    n = len(D)
    return [[(1 - delta) * D[y][z] + delta * E[y][z]
             for z in range(n)] for y in range(n)]


def uniform_denoiser(n):
    return [[F(1, n)] * n for _ in range(n)]


def temperature_denoiser(D, power):
    """D_power[y][z] ti le D[y][z]^power theo y (power nguyen duong)."""
    n = len(D)
    out = [[F(0)] * n for _ in range(n)]
    for z in range(n):
        col = normalize([D[y][z] ** power for y in range(n)])
        for y in range(n):
            out[y][z] = col[y]
    return out


# --- Mo hinh bit san pham: X = {0,1}^d, prior Bernoulli(p) doc lap,
# lam nhieu lat moi bit voi xac suat eps (khu nhieu exact theo tung toa do).

def bit_states(d):
    return list(product([0, 1], repeat=d))


def bit_prior(d, p):
    return normalize([p ** sum(s) * (1 - p) ** (d - sum(s))
                      for s in bit_states(d)])


def bit_noise(d, eps):
    states = bit_states(d)
    return [[eps ** sum(a != b for a, b in zip(s, t)) *
             (1 - eps) ** (d - sum(a != b for a, b in zip(s, t)))
             for t in states] for s in states]


def hamming2_factory(states):
    return lambda i, j: F(sum(a != b for a, b in zip(states[i], states[j])))


def chain_kernel(n, eps):
    """Lam nhieu tren duong thang 0..n-1: o lai 1-eps, nhay +-1 eps/2
    (bien phan xa: phan nhay ra ngoai quay ve chinh no)."""
    N = [[F(0)] * n for _ in range(n)]
    for x in range(n):
        N[x][x] += 1 - eps
        for dx in (-1, 1):
            y = x + dx
            N[x][y if 0 <= y < n else x] += eps / 2
    return N


def width_kernel(n, base):
    """Lam nhieu tren duong thang: N[x][z] ti le base^((x-z)^2).
    base nho = nhieu hep cuc bo, base = 1 = nhieu deu toan cuc."""
    return [normalize([base ** ((x - z) ** 2) for z in range(n)])
            for x in range(n)]


def random_rational_kernel(rng, n, hi=5):
    N = []
    for _ in range(n):
        N.append(normalize([F(rng.randint(1, hi)) for _ in range(n)]))
    return N


def random_rational_prior(rng, n, hi=5):
    return normalize([F(rng.randint(1, hi)) for _ in range(n)])
