"""Numerical label and physical winner sweep on Boxoban valid/007.

Adapted from the valid/006 tolerance and joint search in the same study.
All inputs are read-only. The independent check is in verify.py.
"""
import argparse
import csv
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[k] = '1'

import numpy as np
from numpy.linalg import norm

TOL = 1e-7


def archive(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def cases(src):
    """Read the full panel in shard order and expand its selected certificates."""
    d = archive(src / 'inputs.npz')
    for part in range(8):
        shard = src / f'shard{part}'
        cs = archive(shard.with_suffix('.npz'))
        with shard.with_suffix('.csv').open(newline='', encoding='utf-8') as in_f:
            rows = list(csv.DictReader(in_f))
        q = 0
        for a, row in enumerate(rows):
            m = int(row['m'])
            sl = slice(q, q + m)
            q += m
            if int(row['label_conflict']) == 0:
                continue
            i = int(row['idx'])
            j = int(np.flatnonzero(d['seeds'] == int(row['seed']))[0])
            assert d['source'][i] == int(row['source'])
            x = d['x'][i, 1:].astype(float).ravel()
            wall = d['x'][i, 0] > 0
            ix = np.flatnonzero((d['truth'][i] == x).all(1))
            assert len(ix) == m
            t = d['p'][j, i, ix].astype(float)
            mu = t.mean(0)
            g = d['goals'][slice(*d['offsets'][i:i + 2])].astype(float)
            layers = ('0.weight', '0.bias', '2.weight', '2.bias')
            W, b, L, c = [d['read.' + k][j].astype(float) for k in layers]
            W = W @ np.eye(200)[d['crop'][i]]
            # F spans floor changes with each channel total fixed.
            # C spans command changes with the centroid fixed.
            f = np.eye(100)[:, ~wall]
            F = np.kron(np.eye(2), np.linalg.qr(f[:, 1:] - f[:, :1])[0])
            C = np.linalg.qr(np.eye(m)[:, 1:] - 1 / m)[0]
            H = W @ F
            h = (mu - x) @ W.T + b
            E = norm(t - mu)**2
            G = (g - (mu if m == 2 else g.mean(0))) @ F
            K = G.T @ G
            v, s, A = [cs[k][sl] for k in ('v', 's', 'A')]
            lam = cs['lam'][a]
            rivals = -v.copy()
            rivals[np.arange(m), ix] = 0
            assert rivals.min() >= 0 and abs(rivals.sum() - 1) < 1e-10 and norm(v.sum(1)) < 1e-10
            assert s.min() > 0 and A.min() >= 0 and A.max() <= 1 and lam > 0
            u = v @ L
            qd = np.maximum(u, 0) / (4 * s)
            linear = np.minimum(u, 0) * A + 2 * (s + h) * qd
            const = (((s + h)**2) * qd + np.minimum(u, 0) * A * h).sum() + (v * c).sum()
            r = (C.T @ linear @ H).ravel()
            Q = np.zeros((len(r), len(r)))
            for axis, p in zip(C, qd, strict=True):
                Q += np.kron(np.outer(axis, axis), H.T @ (p[:, None] * H))
            B = np.kron(np.eye(m - 1), K)
            init = [cs[k][a, :m] for k in ('ties', 'labels', 'head') if norm(cs[k][a, :m]) > 0]
            # Singleton rows stay fixed. Compare the group mean cost to their minimum.
            p = d['p'][j, i].astype(float)
            costs = ((p[:, None] - g)**2).sum(2)
            other = np.delete(costs, ix, axis=0).min(0)
            gap = costs[ix].mean(0) - other
            if abs(gap).min() <= 1.e-9:
                raise ValueError("Near-tied reference. Count this case as unresolved.")
            yield dict(other=other, sign=np.sign(gap), source=int(row['source']),
                       seed=int(row['seed']), m=m, n=len(g), ix=ix, x=x, mu=mu, wall=wall,
                       g=g, W=W, b=b, L=L, c=c, F=F, C=C, H=H, h=h, E=E,
                       K=K, const=const, r=r, Q=Q, B=B, lam=lam, init=init)
        assert q == len(cs['v'])


def bound(m, n, const, r, Q, B, E, lam, eta, **_):
    M = lam * np.eye(len(Q)) - Q + eta * B
    a = np.linalg.solve(np.linalg.cholesky(M), r)
    U = const + lam * E + .25 * (a @ a)
    return U, np.sqrt(4 * max(0, -U - TOL) / (m * n * eta))


def lower(case):
    # Minimize the completion in lambda for each penalty on a logarithmic grid.
    # Only the explicit positive-definite check in bound() certifies a value.
    E, Q, B, r = [case[k] for k in ('E', 'Q', 'B', 'r')]
    best = (0., 0., np.inf, 0.)
    for eta in np.logspace(-4, 7, 45):
        d, P = np.linalg.eigh(Q - eta * B)
        w = (P.T @ r)**2
        lo = max(0, d[-1])
        hi = lo + norm(r) / (2 * np.sqrt(E)) + 1e-9
        for _ in range(35):
            z = (lo + hi) * .5
            if (w / (z - d)**2).sum() > 4 * E:
                lo = z
            else:
                hi = z
        trial = dict(case, lam=hi + 1e-8)
        try:
            U, lb = bound(**trial, eta=eta)
        except np.linalg.LinAlgError:
            continue
        best = max(best, (lb, eta, U, trial['lam']))
    return best


def check(y, m, ix, x, mu, wall, g, W, b, L, c, E, **_):
    z = y - mu
    r = z.reshape(m, 2, 100)
    err = max(norm(z.mean(0)), abs(norm(z)**2 - E), abs(r[:, :, wall]).max(), abs(r.sum(2)).max())
    assert err < TOL, err
    logits = np.maximum((y - x) @ W.T + b, 0) @ L.T + c
    scores = logits[np.arange(m), ix].copy()
    logits[np.arange(m), ix] = -np.inf
    margin = (scores - logits.max(1)).min()
    costs = ((y[:, None] - g)**2).sum(2)
    rms = np.sqrt(np.mean((costs - costs.mean(0))**2))
    return rms, margin, err


def search(m, n, ix, mu, g, L, c, F, C, H, h, E, K, init, **_):
    from scipy.optimize import minimize
    # Parameterize the centered sphere. Optimize the RMS directly using exact gradients.
    D = (g.mean(0) - mu) @ F
    target = np.eye(4)[ix]
    J = (target[:, None] - np.eye(4))[target == 0].reshape(m, 3, 4)
    JL = J @ L

    def obj(v):
        z = C @ v.reshape(m - 1, -1)
        a = z @ K * (4 / (m * n))
        f = (z * a).sum()
        if m == 3:
            u = (z * z).sum(1) - 2 * z @ D
            u -= u.mean()
            f += u @ u / m
            a += (2 / m) * u[:, None] * (z - D)
        rms = np.sqrt(max(f, 1e-18))
        return 10 * rms, (10 / rms) * (C.T @ a).ravel()

    def con(v):
        z = C @ v.reshape(m - 1, -1)
        logits = np.maximum(z @ H.T + h, 0) @ L.T + c
        return np.r_[(J @ logits[:, :, None]).ravel() - .00101, v @ v - E]

    def jac(v):
        z = C @ v.reshape(m - 1, -1)
        df = (JL * ((z @ H.T + h) > 0)[:, None]) @ H
        return np.vstack(((df[:, :, None, :] * C[:, None, :, None]).reshape(-1, len(v)), 2 * v))

    def pos(v):
        return con(v)[:-1]

    def der(v):
        return jac(v)[:-1]

    constraints = [dict(type='eq', fun=lambda v: v @ v - E, jac=lambda v: 2 * v),
                   dict(type='ineq', fun=pos, jac=der)]
    cand = []
    for y in init[1:]:
        v = (C.T @ (y - mu) @ F).ravel()
        if pos(v).min() >= -9e-6:
            cand.append((obj(v)[0], v))
    assert cand

    def save(u):
        if norm(u) < 1e-10:
            return
        u = u * np.sqrt(E) / norm(u)
        if pos(u).min() > -9e-6:
            cand.append((obj(u)[0], u))

    start = min(cand, key=lambda p: p[0])[1]
    tie = (C.T @ (init[0] - mu) @ F).ravel()
    for v in (start, tie):
        res = minimize(obj, v, jac=True, method='SLSQP', constraints=constraints, callback=save,
                       options=dict(ftol=1e-10, maxiter=135))
        save(res.x)
        if min(p[0] for p in cand) < .0099:
            break
    if min(p[0] for p in cand) > .10:
        # A larger requested margin gives more room for energy renormalization.
        for weight in (.15, .5, .85, 0., 1.):
            if min(p[0] for p in cand) < .0999:
                break
            v = (1 - weight) * tie + weight * start
            v = v * np.sqrt(E) / norm(v)
            constraints[1]['fun'] = lambda v: pos(v) - .001
            res = minimize(obj, v, jac=True, method='SLSQP', constraints=constraints, callback=save,
                           options=dict(ftol=1e-9, maxiter=180))
            save(res.x)
    v = min(cand, key=lambda p: p[0])[1]
    return mu + C @ v.reshape(m - 1, -1) @ F.T


def slack(y, g, other, sign):
    return ((((y[:, None] - g)**2).sum(2) - other) * sign).min()


def repair(y, other, sign, m, n, ix, mu, g, L, c, F, C, H, h, E, K, **_):
    """Try the original winner repair. Return the label table if it fails."""
    from scipy.optimize import minimize
    target = np.eye(4)[ix]
    J = (target[:, None] - np.eye(4))[target == 0].reshape(m, 3, 4)
    JL = J @ L
    radius = np.sqrt(E)
    D = (mu - g) @ F
    off = ((mu - g)**2).sum(1) - other

    def func(v):
        scale = radius / norm(v)
        z = C @ v.reshape(m - 1, -1) * scale
        pre = z @ H.T + h
        logits = np.maximum(pre, 0) @ L.T + c
        margins = (J @ logits[:, :, None]).reshape(m, 3)
        shifts = 2 * z @ D.T + ((z * z).sum(1) - E / m)[:, None]
        signed = sign * (shifts + E / m + off)
        bad = np.minimum(signed - 2e-6, 0)
        mis = np.minimum(margins - .0013, 0)
        value = .5 * ((bad**2).sum() + (mis**2).sum() + weight * (shifts**2).mean())
        df = bad * sign + weight * shifts / (m * n)
        grad = 2 * (df @ D + df.sum(1, keepdims=True) * z)
        grad += (((mis[:, None, :] @ JL)[:, 0]) * (pre > 0)) @ H
        grad -= z * (z * grad).sum() / E
        return value, scale * (C.T @ grad).ravel()

    v = (C.T @ (y - mu) @ F).ravel()
    for weight in (1e-3, 1e-5, 0.):
        r = minimize(func, v, jac=True, method='L-BFGS-B',
                     options=dict(ftol=1e-19, gtol=1e-12, maxiter=350))
        v = r.x * radius / norm(r.x)
        new = mu + C @ v.reshape(m - 1, -1) @ F.T
        if slack(new, g, other, sign) > 1e-8:
            logits = np.maximum((new - mu) @ F @ H.T + h, 0) @ L.T + c
            if (J @ logits[:, :, None]).min() > .001:
                return new
    return y


def solve(case):
    y = search(**case)
    rms, margin, residual = check(y, **case)
    if margin <= 0.001:
        raise ValueError("No verified label witness")
    lb, eta, u, lam = lower(case)
    if lb > rms or eta == 0:
        raise ValueError("Inconsistent lower bound")
    gap = slack(y, case["g"], case["other"], case["sign"])
    q = y if gap > 1e-8 else repair(y, **case)
    joint_rms, joint_margin, joint_residual = check(q, **case)
    joint_gap = slack(q, case["g"], case["other"], case["sign"])
    if joint_margin <= 0.001:
        raise ValueError("Invalid repair")
    row = {k: case[k] for k in ("source", "seed", "m", "n")}
    row.update(lower=lb, eta=eta, lam=lam, U=u, rms=rms, margin=margin, slack=gap,
               residual=residual, joint_rms=joint_rms, joint_margin=joint_margin,
               joint_slack=joint_gap, joint_residual=joint_residual)
    return row, y, q


def run(panel, out, jobs):
    if not __debug__:
        raise SystemExit("Run without -O so the checks stay active.")
    out.mkdir(parents=True, exist_ok=False)
    rows, labels, winners = [], [], []
    with ProcessPoolExecutor(jobs) as pool:
        for row, y, q in pool.map(solve, cases(panel)):
            rows.append(row)
            labels.append(y)
            winners.append(q)
            if len(rows) % 10 == 0:
                print(f"{len(rows)} menus evaluated", flush=True)
    if len(rows) != 131:
        raise ValueError("Expected all 131 valid/007 conflicts")
    np.savez_compressed(out / "witnesses.npz", labels=np.vstack(labels),
                        winners=np.vstack(winners))
    with (out / "sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for tol in (0.0001, 0.001, 0.01, 0.1):
        neg = sum(r["lower"] > tol for r in rows)
        pos = sum(r["rms"] <= tol for r in rows)
        auto = sum(r["rms"] <= tol and r["slack"] > 1e-8 for r in rows)
        both = sum(r["joint_rms"] <= tol and r["joint_slack"] > 1e-8 for r in rows)
        print(f"{tol:g} excluded {neg} labels {pos} open {len(rows)-neg-pos} "
              f"already safe {auto} joint {both}")
    print("Run verify.py to check the saved results and generate summaries.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="New results folder")
    parser.add_argument("--jobs", type=int, default=1, choices=(1, 2, 3))
    args = parser.parse_args()
    run(args.panel, args.out, args.jobs)
