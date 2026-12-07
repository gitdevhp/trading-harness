"""Small-cluster inference for the 2024 diagnostics: numpy only (scipy is
used in tests for cross-checks, never required).

Clusters are usually the 11 decision months, so every test here is built
for few clusters:

wild_cluster_bootstrap_mean / _coef
    OLS with CR1 cluster-robust standard errors,
        V = c * (X'X)^-1 (sum_g X_g' e_g e_g' X_g) (X'X)^-1,
        c = G/(G-1) * (N-1)/(N-K),
    t = (b_j - null) / se_j. p values come from the restricted wild cluster
    bootstrap (WCR, Cameron-Gelbach-Miller 2008; Webb 2023 six-point weights by
    default): fit the model with b_j = null imposed, y* = yhat_r + v_g * u_r,
    refit and studentise each draw with its own CR1 se. p_two = share of
    |t*| >= |t|, p_greater = share of t* >= t, p_less = share of t* <= t.
    ci95 is the percentile-t interval from the unrestricted wild bootstrap
    (y* = yhat + v_g * e): [b - q(0.975) se, b - q(0.025) se]. It is a
    separate bootstrap, so at the boundary it can disagree with the WCR p.
    The bootstrap is computed in closed form from G x G cluster matrices, so
    B = 9999 costs O(B G^2).
sign_flip_permutation
    exact (all 2^G patterns when 2^G <= n_perm) or Monte Carlo test of the
    mean: T = sum_g D_g / N with D_g = sum_{i in g} (y_i - null); T* flips
    the sign of whole clusters. Valid when cluster sums are symmetric about
    the null.
permutation_corr
    correlation test that permutes y across month blocks (y constant within
    each cluster, e.g. a month's market return, or equal block sizes).
cochran_q, chi2_sf, fisher_exact_2x2 (math.comb), spearman, pearson.

Missing values: wild_cluster_bootstrap_mean, wild_cluster_bootstrap_coef,
ols_cr1, sign_flip_permutation, permutation_corr and cochran_q raise
ValueError on any NaN or infinite input (and on length mismatches). A NaN
would otherwise turn into t = inf and p = 0. Callers drop or impute missing
observations themselves and report how many they dropped.
"""
import itertools
import math

import numpy as np
import pandas as pd

_WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])


def _finite(name, values):
    """values as a float array; ValueError naming the count of NaN / inf values."""
    arr = np.asarray(values, dtype=float)
    bad = int(arr.size - np.isfinite(arr).sum())
    if bad:
        raise ValueError(f"{name} has {bad} non-finite value(s) (NaN or inf) out of {arr.size}: drop or impute "
                         f"missing observations explicitly and report how many were dropped")
    return arr


def _same_length(n, clusters, name="y"):
    if len(clusters) != n:
        raise ValueError(f"{name} has {n} values but clusters has {len(clusters)}")


def cluster_codes(clusters):
    """(integer codes 0..G-1, G) for any hashable cluster labels."""
    codes, uniques = pd.factorize(pd.Series(list(clusters)), sort=True)
    if (codes < 0).any():
        raise ValueError("cluster labels must not be missing")
    return np.asarray(codes, dtype=int), len(uniques)


def draw_weights(rng, B, G, kind="webb"):
    """B x G wild bootstrap weights. kind: webb (six-point, Webb 2023),
    rademacher (+-1; all 2^G patterns when 2^G <= B), mammen (two-point)."""
    if kind == "webb":
        return _WEBB[rng.integers(0, 6, size=(B, G))]
    if kind == "rademacher":
        if 2 ** G <= B:
            return ((np.arange(2 ** G)[:, None] >> np.arange(G)) & 1) * 2.0 - 1.0
        return rng.choice(np.array([-1.0, 1.0]), size=(B, G))
    if kind == "mammen":
        s5 = math.sqrt(5.0)
        lo, hi = (1 - s5) / 2, (1 + s5) / 2
        p_lo = (s5 + 1) / (2 * s5)
        return np.where(rng.random((B, G)) < p_lo, lo, hi)
    raise ValueError(f"unknown weights {kind!r}")


def _t_star(num, scores, c):
    se = np.sqrt(c * (scores ** 2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, num / np.where(se > 0, se, 1.0), np.sign(num) * np.inf)
    return np.nan_to_num(t, nan=0.0)


def _pvals(t, tstar):
    return {"p_two": float(np.mean(np.abs(tstar) >= abs(t))),
            "p_greater": float(np.mean(tstar >= t)),
            "p_less": float(np.mean(tstar <= t))}


def wild_cluster_bootstrap_mean(y, clusters, B=9999, seed=0, weights="webb", null=0.0):
    """Mean of y with CR1 se, WCR p values (null imposed) and a percentile-t
    95% CI. Returns {mean, se, t, p_two, p_greater, p_less, ci95, n,
    n_clusters, B, weights, null}. Raises ValueError on NaN / inf in y."""
    y = _finite("y", y).ravel()
    clusters = list(clusters)
    _same_length(len(y), clusters)
    codes, G = cluster_codes(clusters)
    if G < 2:
        raise ValueError("need at least 2 clusters")
    N = len(y)
    n_g = np.bincount(codes, minlength=G).astype(float)
    mean = float(y.mean())
    e = y - mean
    S = np.bincount(codes, weights=e, minlength=G)
    c = G / (G - 1)
    se = float(math.sqrt(c * float((S ** 2).sum())) / N)
    t = (mean - null) / se if se > 0 else math.copysign(math.inf, mean - null) if mean != null else 0.0

    rng = np.random.default_rng(seed)
    V = draw_weights(rng, B, G, weights)
    U = np.bincount(codes, weights=y - null, minlength=G)
    num = (V * U).sum(axis=1) / N                       # mean* - null
    scores = (V * U - n_g * num[:, None]) / N           # cluster sums of residuals*, / N
    tstar = _t_star(num, scores, c)

    numu = (V * S).sum(axis=1) / N                      # unrestricted: mean* - mean
    scoresu = (V * S - n_g * numu[:, None]) / N
    tu = _t_star(numu, scoresu, c)
    q_lo, q_hi = np.quantile(tu, [0.025, 0.975])
    out = {"mean": mean, "se": se, "t": float(t), **_pvals(t, tstar),
           "ci95": (float(mean - q_hi * se), float(mean - q_lo * se)),
           "n": N, "n_clusters": G, "B": int(V.shape[0]), "weights": weights, "null": null}
    return out


def ols_cr1(y, X, clusters):
    """(beta, se, V) with CR1 cluster-robust covariance. Raises ValueError on
    NaN / inf in y or X."""
    y = _finite("y", y).ravel()
    X = _finite("X", X)
    if X.ndim == 1:
        X = X[:, None]
    clusters = list(clusters)
    _same_length(len(y), clusters)
    if X.shape[0] != len(y):
        raise ValueError(f"X has {X.shape[0]} rows but y has {len(y)} values")
    codes, G = cluster_codes(clusters)
    N, K = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    meat = np.zeros((K, K))
    for g in range(G):
        s = X[codes == g].T @ e[codes == g]
        meat += np.outer(s, s)
    c = G / (G - 1) * (N - 1) / (N - K)
    V = c * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.diag(V)), V


def wild_cluster_bootstrap_coef(y, X, clusters, coef, B=9999, seed=0, weights="webb", null=0.0):
    """OLS coefficient coef (column index, or name when X is a DataFrame) with
    CR1 se, WCR p values for H0: b_coef = null, and a percentile-t 95% CI.
    X must contain the intercept column if one is wanted. Returns {coef, se,
    t, p_two, p_greater, p_less, ci95, beta, names, n, n_clusters, B, weights,
    null}. Raises ValueError on NaN / inf in y or X."""
    names = list(X.columns) if isinstance(X, pd.DataFrame) else None
    j = names.index(coef) if (names is not None and not isinstance(coef, (int, np.integer))) else int(coef)
    y = _finite("y", y).ravel()
    X = _finite("X", X)
    if X.ndim == 1:
        X = X[:, None]
    clusters = list(clusters)
    _same_length(len(y), clusters)
    if X.shape[0] != len(y):
        raise ValueError(f"X has {X.shape[0]} rows but y has {len(y)} values")
    codes, G = cluster_codes(clusters)
    if G < 2:
        raise ValueError("need at least 2 clusters")
    N, K = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    e = y - X @ beta
    h = X @ XtX_inv[:, j]                                # b_j = h'y
    c = G / (G - 1) * (N - 1) / (N - K)
    se = float(math.sqrt(c * float((np.bincount(codes, weights=h * e, minlength=G) ** 2).sum())))
    bj = float(beta[j])
    t = (bj - null) / se if se > 0 else (math.copysign(math.inf, bj - null) if bj != null else 0.0)

    D = np.zeros((N, G))
    D[np.arange(N), codes] = 1.0
    H = D * h[:, None]                                   # N x G: h_i 1{g(i) = g}
    Q = H - X @ (XtX_inv @ (X.T @ H))                    # M H, M = I - X (X'X)^-1 X'

    Xr = np.delete(X, j, axis=1)
    yr = y - null * X[:, j]
    if Xr.shape[1]:
        br = np.linalg.lstsq(Xr, yr, rcond=None)[0]
        u = yr - Xr @ br
    else:
        u = yr

    rng = np.random.default_rng(seed)
    V = draw_weights(rng, B, G, weights)
    num = V @ np.bincount(codes, weights=h * u, minlength=G)       # b*_j - null
    C = (Q * u[:, None]).T @ D                                     # C[g, g'] = sum_{i in g'} Q[i, g] u_i
    tstar = _t_star(num, V @ C.T, c)

    numu = V @ np.bincount(codes, weights=h * e, minlength=G)      # b*_j - b_j
    Cu = (Q * e[:, None]).T @ D
    tu = _t_star(numu, V @ Cu.T, c)
    q_lo, q_hi = np.quantile(tu, [0.025, 0.975])
    return {"coef": bj, "se": se, "t": float(t), **_pvals(t, tstar),
            "ci95": (float(bj - q_hi * se), float(bj - q_lo * se)),
            "beta": beta.tolist(), "names": names, "n": N, "n_clusters": G, "B": int(V.shape[0]),
            "weights": weights, "null": null}


def sign_flip_permutation(y, clusters, n_perm=9999, seed=0, null=0.0, exact=None):
    """Cluster sign-flip test of mean(y) = null. exact=None enumerates all
    2^G patterns when 2^G <= n_perm (p = share of patterns at least as
    extreme, identity included); otherwise n_perm random patterns with
    p = (1 + count) / (1 + n_perm). Returns {mean, p_two, p_greater, p_less,
    n_perm, exact, n_clusters}. Raises ValueError on NaN / inf in y."""
    y = _finite("y", y).ravel()
    clusters = list(clusters)
    _same_length(len(y), clusters)
    codes, G = cluster_codes(clusters)
    N = len(y)
    d = np.bincount(codes, weights=y - null, minlength=G)
    T = float(d.sum() / N)
    if exact is None:
        exact = 2 ** G <= n_perm
    if exact:
        if G > 22:
            raise ValueError("too many clusters to enumerate")
        S = ((np.arange(2 ** G)[:, None] >> np.arange(G)) & 1) * 2.0 - 1.0
    else:
        S = np.random.default_rng(seed).choice(np.array([-1.0, 1.0]), size=(n_perm, G))
    Ts = S @ d / N
    tol = 1e-12 * max(1.0, abs(T))
    counts = (np.sum(np.abs(Ts) >= abs(T) - tol), np.sum(Ts >= T - tol), np.sum(Ts <= T + tol))
    if exact:
        ps = [float(k) / len(Ts) for k in counts]
    else:
        ps = [float((1.0 + k) / (1.0 + len(Ts))) for k in counts]
    return {"mean": T + null, "p_two": ps[0], "p_greater": ps[1], "p_less": ps[2],
            "n_perm": int(len(Ts)), "exact": bool(exact), "n_clusters": G}


def rankdata(x):
    """Average ranks (1..n), ties shared."""
    return pd.Series(np.asarray(x, dtype=float)).rank(method="average").to_numpy()


def pearson(x, y):
    x = np.asarray(x, dtype=float) - np.mean(x)
    y = np.asarray(y, dtype=float) - np.mean(y)
    den = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    return float((x * y).sum() / den) if den > 0 else float("nan")


def spearman(x, y):
    """Spearman's rho: Pearson correlation of average ranks."""
    return pearson(rankdata(x), rankdata(y))


def _row_corr(xc, Y):
    """Pearson correlation of centred vector xc with every row of Y."""
    Yc = Y - Y.mean(axis=1, keepdims=True)
    den = np.sqrt((xc ** 2).sum() * (Yc ** 2).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, (Yc @ xc) / np.where(den > 0, den, 1.0), 0.0)


def permutation_corr(x, y, clusters, n_perm=9999, seed=0, method="spearman"):
    """Correlation of x and y with a month-block permutation p value: whole
    clusters of y are permuted across clusters, x stays in place.
    Either y is constant within each cluster (a month-level variable: month g
    receives month pi(g)'s value, any cluster sizes), or all clusters have the
    same size (block pi(g) is moved, keeping its within-block order).
    Otherwise ValueError. Exact over all G! permutations when G! <= n_perm.
    Returns {r, method, p_two, p_greater, p_less, n_perm, exact, mode}.
    Raises ValueError on NaN / inf in x or y."""
    x = _finite("x", x).ravel()
    y = _finite("y", y).ravel()
    clusters = list(clusters)
    if len(x) != len(y):
        raise ValueError(f"x has {len(x)} values but y has {len(y)}")
    _same_length(len(y), clusters)
    codes, G = cluster_codes(clusters)
    N = len(y)
    if method not in ("spearman", "pearson"):
        raise ValueError("method must be spearman or pearson")
    corr = spearman if method == "spearman" else pearson
    r = corr(x, y)
    blocks = [np.where(codes == g)[0] for g in range(G)]
    if all(np.ptp(y[b]) == 0 for b in blocks):
        mode = "cluster_constant"
        yc = np.array([y[b[0]] for b in blocks])
    elif len({len(b) for b in blocks}) == 1:
        mode = "equal_blocks"
    else:
        raise ValueError("permutation_corr needs y constant within clusters or equal cluster sizes")
    exact = math.factorial(G) <= n_perm
    if exact:
        perms = np.array(list(itertools.permutations(range(G))), dtype=int)
    else:
        rng = np.random.default_rng(seed)
        perms = np.array([rng.permutation(G) for _ in range(n_perm)], dtype=int)
    xs = rankdata(x) if method == "spearman" else x
    xc = xs - xs.mean()
    rs = []
    for start in range(0, len(perms), 1000):
        P = perms[start:start + 1000]
        if mode == "cluster_constant":
            Y = yc[P][:, codes]
        else:
            Y = np.empty((len(P), N))
            for g, b in enumerate(blocks):
                Y[:, b] = y[np.stack([blocks[k] for k in P[:, g]])]
        if method == "spearman":
            Y = pd.DataFrame(Y).rank(axis=1, method="average").to_numpy()
        rs.append(_row_corr(xc, Y))
    rs = np.concatenate(rs)
    tol = 1e-12
    counts = (np.sum(np.abs(rs) >= abs(r) - tol), np.sum(rs >= r - tol), np.sum(rs <= r + tol))
    ps = [float(k) / len(rs) for k in counts] if exact else [float((1.0 + k) / (1.0 + len(rs)))
                                                                for k in counts]
    return {"r": r, "method": method, "p_two": ps[0], "p_greater": ps[1], "p_less": ps[2],
            "n_perm": int(len(rs)), "exact": bool(exact), "mode": mode}


def _gammaincc(a, x):
    """Regularised upper incomplete gamma Q(a, x) (series / Lentz continued fraction)."""
    if x <= 0:
        return 1.0
    log_pre = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1.0:
        ap, s = a, 1.0 / a
        delta = s
        for _ in range(10000):
            ap += 1.0
            delta *= x / ap
            s += delta
            if abs(delta) < abs(s) * 1e-16:
                break
        return max(0.0, 1.0 - s * math.exp(log_pre))
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return math.exp(log_pre) * h


def chi2_sf(x, df):
    """P(chi2_df >= x)."""
    if df <= 0:
        raise ValueError("df must be positive")
    return _gammaincc(df / 2.0, x / 2.0)


def cochran_q(effects, ses):
    """Fixed-effect heterogeneity test. w = 1/se^2, pooled = sum(w e)/sum(w),
    Q = sum w (e - pooled)^2 ~ chi2(k-1) under homogeneity, I2 = max(0, (Q - df)/Q).
    Returns {Q, df, p, pooled, pooled_se, I2, k}. Raises ValueError on NaN /
    inf effects or ses."""
    e = _finite("effects", effects).ravel()
    s = _finite("ses", ses).ravel()
    if len(e) != len(s):
        raise ValueError(f"{len(e)} effects but {len(s)} standard errors")
    if (s <= 0).any():
        raise ValueError("standard errors must be positive")
    w = 1.0 / s ** 2
    pooled = float((w * e).sum() / w.sum())
    Q = float((w * (e - pooled) ** 2).sum())
    df = len(e) - 1
    return {"Q": Q, "df": df, "p": chi2_sf(Q, df) if df > 0 else float("nan"), "pooled": pooled,
            "pooled_se": float(1.0 / math.sqrt(w.sum())), "I2": max(0.0, (Q - df) / Q) if Q > 0 else 0.0,
            "k": len(e)}


def fisher_exact_2x2(table, alternative="two-sided"):
    """Fisher's exact test of [[a, b], [c, d]] by the hypergeometric law of a
    given the margins (exact big-integer math.comb). two-sided sums every
    table no more likely than the observed one (relative tolerance 1e-7, as
    scipy does); greater: P(X >= a); less: P(X <= a). Returns (odds_ratio, p)."""
    (a, b), (c, d) = [[int(v) for v in row] for row in table]
    if min(a, b, c, d) < 0:
        raise ValueError("counts must be non-negative")
    r1, r2, c1 = a + b, c + d, a + c
    n = r1 + r2
    lo, hi = max(0, c1 - r2), min(r1, c1)
    denom = math.comb(n, c1)
    pmf = {k: math.comb(r1, k) * math.comb(r2, c1 - k) / denom for k in range(lo, hi + 1)}
    if b * c == 0:
        odds = float("nan") if a * d == 0 else float("inf")
    else:
        odds = (a * d) / (b * c)
    if alternative == "greater":
        p = sum(v for k, v in pmf.items() if k >= a)
    elif alternative == "less":
        p = sum(v for k, v in pmf.items() if k <= a)
    elif alternative == "two-sided":
        p_obs = pmf[a]
        p = sum(v for v in pmf.values() if v <= p_obs * (1 + 1e-7))
    else:
        raise ValueError("alternative must be two-sided, greater or less")
    return odds, min(1.0, float(p))
