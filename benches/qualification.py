"""Analyze the prospective indexed panel. The inputs must agree byte for byte."""
import csv
import hashlib
from pathlib import Path
import sys

import mpmath as mp
import numpy as np
from scipy.stats import beta, binom

mp.mp.dps = 80
joint = sys.argv[1] == "--joint"
n, tests = 131072, 10 if joint else 21
alpha = .01 / tests
paths = list(map(Path, sys.argv[2 if joint else 1:]))
assert len(paths) >= 2
cache = {}
rows = []


def samples(i):
    if i not in cache:
        data = [(path / f"{i}.bin").read_bytes() for path in paths]
        assert all(b == data[0] for b in data), f"replay mismatch on draw {i}"
        if joint:
            x = np.frombuffer(data[0], "<u8" if i >= 5 else "<f8")
            if i >= 5:
                x = x.reshape(2, n).T
                assert np.isin(x, [1, 2]).all()
            elif i != 4:
                x = x.reshape(n, 3 if i == 3 else 2)
        else:
            x = np.frombuffer(data[0], "<f8" if i < 11 or i == 19 else "<u4")
        assert len(x) == n and np.isfinite(x).all()
        cache[i] = x
    return cache[i]


def event(i, name, observed, target):
    p = float(target)
    assert observed.shape == (n,)
    k = int(np.sum(observed))
    lo = int(binom.ppf(alpha/2, n, p))
    hi = int(binom.isf(alpha/2, n, p))
    assert binom.cdf(lo-1, n, p) <= alpha/2 and binom.sf(hi, n, p) <= alpha/2
    power = min(binom.cdf(lo-1, n, q) + binom.sf(hi, n, q) for q in (p-.01, p+.01))
    raw = min(1, 2*min(binom.cdf(k, n, p), binom.sf(k-1, n, p)))
    sample = samples(i)
    if joint and i >= 5:
        sample = sample.T
    rows.append(dict(draw=i, event=name, n=n, successes=k, target=p, estimate=k/n,
                     low=beta.ppf(alpha/2, k, n-k+1) if k else 0,
                     high=beta.isf(alpha/2, k+1, n-k) if k<n else 1,
                     p_value=raw, min_power=power,
                     sha256=hashlib.sha256(sample.tobytes()).hexdigest()))


def before(t):
    return (mp.mpf(float(t)) + mp.mpf(float(np.nextafter(float(t), -np.inf))))/2


def cdf(i, name, threshold, law):
    event(i, name, samples(i) < threshold, law(before(threshold)))


if joint:
    for i, target in enumerate([2/3, .25]):
        x, y = samples(i).T
        event(i, "matching_signs", (x < 0) == (y < 0), target)
        print(f"draw={i} covariance={np.cov(x,y)[0,1]:.8f}", file=sys.stderr)
    event(0, "first_tail", samples(0)[:, 0] > 1, mp.ncdf(-1))
    x, y = samples(2).T
    event(2, "circular_tail", x*x + y*y > 2, mp.exp(-1))
    event(2, "first_quadrant", (x>0) & (y>0), .25)
    xyz = samples(3)
    error = np.max(np.abs((xyz*xyz).sum(axis=1)-1))
    print(f"max squared length error={error:.6g}", file=sys.stderr)
    assert error <= 2e-15
    event(3, "sphere_cap", xyz[:, 2] > .5, .25)
    assert np.isin(samples(4), [-1, 1]).all()
    event(4, "mixture", samples(4) < 0, .25)
    event(5, "pair_11", (samples(5)==1).all(axis=1), 3/16)
    event(5, "pair_22", (samples(5)==2).all(axis=1), 3/8)
    x, y = samples(6).T
    event(6, "wrapped_step", x != y, .25)
else:
    cdf(0, "uniform", .5, lambda x: x)
    cdf(1, "normal", 0, mp.ncdf)
    event(1, "normal_tail", samples(1)>2, mp.ncdf(-(mp.mpf(2)+float(np.nextafter(2., np.inf)))/2))
    cdf(2, "exponential", .5, lambda x: 1-mp.exp(-2*x))
    cdf(3, "lognormal", 1, lambda x: mp.ncdf(mp.log(x)))
    cdf(4, "gamma", 2, lambda x: 1-(1+x)*mp.exp(-x))
    cdf(5, "beta", .5, lambda x: mp.betainc(2, 3, 0, x, regularized=True))
    cdf(6, "weibull", 1, lambda x: 1-mp.exp(-x*x))
    cdf(7, "cauchy", 1, lambda x: .5+mp.atan(x)/mp.pi)
    cdf(8, "student", 0, lambda x: .5*mp.betainc(2.5, .5, 0, 5/(5+x*x), regularized=True))
    cdf(9, "chi_squared", 2, lambda x: 1-mp.exp(-x/2))
    cdf(10, "power_law", 2, lambda x: (1-1/x)*4/3)
    event(11, "bernoulli", samples(11)==1, .25)
    event(12, "binomial", samples(12)<2, .75**8 + 2*.75**7)
    event(13, "poisson", samples(13)==0, mp.exp(-3))
    event(14, "geometric", samples(14)<2, 1-.75**2)
    event(15, "negative_binomial", samples(15)==0, .25**2)
    event(16, "hypergeometric", samples(16)==0, mp.binomial(6,3)/mp.binomial(10,3))
    event(17, "categorical", samples(17)==3, .5)
    event(18, "discrete_uniform", samples(18)==5, 1/7)
    event(19, "sign_agreement", (samples(1)<0)==(samples(19)<0), .5)
assert len(rows) == tests
adjusted = 0
for i, row in enumerate(sorted(rows, key=lambda x: x["p_value"])):
    adjusted = max(adjusted, min(1, (tests-i)*row["p_value"]))
    row.update(holm=adjusted, rejected=int(adjusted<=.01))
out = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
out.writeheader()
out.writerows(rows)
assert all(r["min_power"] >= .9 and not r["rejected"] for r in rows)
