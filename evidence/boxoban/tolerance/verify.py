"""Independent numerical replay of both Boxoban cost-tolerance sweeps.

Reads the original panel inputs and certificates. Does not import the search
module, SciPy, any training libraries or the original verification code.
"""
import argparse
import csv
import math
import os
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


def require(test, description):
    if not test:
        raise ValueError(description)


def close(value, saved, name, atol=1e-10):
    if not math.isclose(value, float(saved), rel_tol=0, abs_tol=atol):
        raise ValueError(f"{name} differs ({value} vs {saved})")


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_archive(path):
    with np.load(path, allow_pickle=False) as f:
        return dict(f)


def solution_files(folder, original):
    if not original:
        return read_csv(folder / "sweep.csv"), load_archive(folder / "witnesses.npz")
    # The earlier panel used two tables and padded triples rather than a
    # continuous array. Convert in memory without changing the source files.
    first = read_csv(folder / "brackets.csv")
    joint = read_csv(folder / "joint.csv")
    y = load_archive(folder / "witnesses.npz")["y"]
    z = load_archive(folder / "joint.npz")["y"]
    labels, winners = [], []
    for a, b, t, q in zip(first, joint, y, z, strict=True):
        for key in ("source", "seed"):
            require(a[key] == b[key], "Mismatched archived case")
        close(float(a["upper"]), b["rms"], "Archived RMS")
        a.update(n=a["goals"], rms=a["upper"], slack=b["slack"],
                 joint_rms=b["joint_rms"], joint_slack=b["joint_slack"],
                 joint_margin=b["margin"], joint_residual=b["residual"])
        count = int(a["m"])
        require(not t[count:].any() and not q[count:].any(), "Nonzero padding")
        labels.append(t[:count])
        winners.append(q[:count])
    return first, dict(labels=np.concatenate(labels), winners=np.concatenate(winners))


def contrasts(size):
    """Helmert columns give an explicit basis orthogonal to the constant."""
    a = np.zeros((size, size - 1))
    for k in range(1, size):
        a[:k, k - 1] = 1
        a[k, k - 1] = -k
        a[:, k - 1] /= math.sqrt(k * (k + 1))
    return a


def upper_bounds(ix, walls, g, mu, energy, hidden, pre, output, bias, cert, row):
    """Rebuild both the exact exclusion and the selected tolerance bound."""
    v, radius, slope, multiplier = cert
    m = len(ix)
    wrong = np.ones(v.shape, bool)
    wrong[np.arange(m), ix] = False
    require(np.max(v[wrong]) <= 0 and np.max(abs(v.sum(axis=1))) < 1e-10,
            "Incorrect mixture signs or row sums")
    close(-v[wrong].sum(), 1, "Margin mixture total")
    require(np.min(radius) > 0 and np.min(slope) >= 0 and np.max(slope) <= 1,
            "Invalid ReLU envelope")

    # For positive coefficients use (x+s)^2/(4s). For negative ones
    # multiply the lower support A x by the negative coefficient.
    factors = v @ output
    a = np.where(factors > 0, factors / (4 * radius), 0.0)
    b = np.where(factors > 0, factors * 0.5, factors * slope)
    c = np.maximum(factors, 0) * radius / 4
    constant = np.sum(a * pre**2 + b * pre + c) + np.sum(v @ bias)
    linear = b + 2 * a * pre

    floor = np.flatnonzero(~walls)
    block = np.zeros((100, len(floor) - 1))
    block[floor] = contrasts(len(floor))
    basis = np.kron(np.eye(2), block)
    goals = (g - (mu if m == 2 else g.mean(axis=0))) @ basis
    coeff = hidden @ basis
    _, values, vectors = np.linalg.svd(goals, full_matrices=len(g) < goals.shape[1])
    kernel = vectors[np.count_nonzero(values > 1e-8):].T
    require(np.linalg.norm(goals @ kernel) < 1e-7, "Inconsistent exact nullspace")
    restricted = coeff @ kernel

    # The earlier exact exclusion relaxes centering in the quadratic terms.
    # Evaluate its rowwise completions in the exact goal kernel.
    exact = constant
    if restricted.shape[1]:
        require(multiplier > 0, "Invalid exact multiplier")
        exact += multiplier * energy
        direction = (linear - linear.mean(axis=0)) @ restricted
        for weights, direction_i in zip(a, direction, strict=True):
            scaled = restricted * np.sqrt(weights[:, None])
            matrix = multiplier * np.eye(restricted.shape[1]) - scaled.T @ scaled
            np.linalg.cholesky(matrix)
            exact += direction_i @ np.linalg.solve(matrix, direction_i) / 4

    # For approximate ties work on the full centered floor space. A single
    # stacked map simultaneously moves all command rows to preactivations.
    eta, lam = float(row["eta"]), float(row["lam"])
    require(any(math.isclose(eta, 10 ** (i / 4), rel_tol=1e-12)
                for i in range(-16, 29)) and lam >= 0, "Invalid penalty or multiplier")
    lift = np.kron(contrasts(m), coeff)
    penalty = np.kron(np.eye(m - 1), goals.T @ goals)
    curv = np.sqrt(a.ravel())[:, None] * lift
    system = lam * np.eye(lift.shape[1]) + eta * penalty - curv.T @ curv
    np.linalg.cholesky(system)
    gradient = lift.T @ linear.ravel()
    u = constant + lam * energy + gradient @ np.linalg.solve(system, gradient) / 4
    lower = math.sqrt(4 * max(0, -u - 1e-7) / (m * len(g) * eta))
    close(u, row["U"], "Completion", atol=1e-7)
    close(lower, row["lower"], "Lower bound", atol=1e-9)
    return exact, u, lower


def verify_case(data, i, j, cs, k, selection, cert, row, table, joint):
    x = data["x"][i, 1:].astype(float).ravel()
    walls = data["x"][i, 0].astype(bool)
    effects = data["truth"][i]
    ix = np.flatnonzero(np.all(effects == x, axis=1))
    other = np.flatnonzero(np.any(effects != x, axis=1))
    require(len(np.unique(effects[other], axis=0)) == len(other),
            "Non-hold commands are not singletons")
    p = data["p"][j, i].astype(float)
    t = p[ix]
    mu = t.mean(axis=0)
    energy = np.sum(np.square(t - mu))
    start, stop = data["offsets"][i:i + 2]
    goals = data["goals"][start:stop].astype(float)
    m = len(ix)
    require(m in (2, 3) and m == int(row["m"]) == int(selection["m"]) and
            len(goals) == int(row["n"]) == int(selection["goals"]), "Case dimensions")
    crop = data["crop"][i]
    w, b, output, bias = (data["read." + name][j].astype(float)
                          for name in ("0.weight", "0.bias", "2.weight", "2.bias"))

    def logits(q):
        pre = (q - x)[:, crop] @ w.T + b
        return np.clip(pre, 0, None) @ output.T + bias

    def margin(q):
        scores = logits(q)
        return min(scores[u, a] - scores[u, r] for u, a in enumerate(ix)
                   for r in range(scores.shape[1]) if a != r)

    def costs(q):
        return np.stack([np.einsum("ij,ij->i", goals - y, goals - y) for y in q])

    original = costs(t)
    reference = original.mean(axis=0)
    singleton = costs(p[other])
    best = singleton.min(axis=0)
    gap = reference - best
    require(np.min(abs(gap)) > 1e-9, "Ambiguous reference")
    if len(other) > 1:
        require(np.all((gap < 0) | (abs(singleton[0] - singleton[1]) > 1e-9)),
                "Ambiguous winning singleton")

    def inspect(q, floor=True, ties=False, preserve=False):
        dev = q - mu
        shifts = dev.reshape(m, 2, 100)
        residual = max(np.linalg.norm(dev.mean(axis=0)), abs(np.sum(dev**2) - energy))
        if floor:
            residual = max(residual, np.max(abs(shifts[:, :, walls])),
                           np.max(abs(shifts.sum(axis=2))))
        scores = costs(q)
        mean_error = np.max(abs(scores.mean(axis=0) - reference))
        require(residual < 1e-7 and mean_error < 1e-7, "Geometry or mean score violation")
        if ties:
            require(np.max(abs(scores - reference)) < 1e-7, "Tie violation")
        if preserve:
            require(np.linalg.norm(logits(q) - logits(t)) < 1e-7, "Logits changed")
        rms = math.sqrt(np.mean(np.var(scores, axis=0)))
        slack = np.min(np.where(gap > 0, scores - best, best - scores))
        return dict(rms=rms, margin=margin(q), slack=slack, residual=residual,
                    mean_error=mean_error)

    # Recheck the three positive controls and original labels for each conflict.
    orig = margin(t)
    ties = inspect(cs["ties"][k, :m], ties=True)
    labels = inspect(cs["labels"][k, :m])
    head = cs["head"][k, :m]
    if head.any():
        candidate = inspect(head, preserve=True)
        if candidate["margin"] > labels["margin"]:
            labels = candidate
    unrestricted = inspect(cs["unrestricted"][k, :m], floor=False, ties=True, preserve=True)
    require(min(orig, labels["margin"], unrestricted["margin"]) > 0.001, "Control margin")
    close(orig, selection["original"], "Original labels", atol=1e-7)
    close(labels["margin"], selection["head_only"], "Floor labels", atol=1e-7)
    close(ties["margin"], selection["tied_margin"], "Tied labels", atol=1e-7)

    # Expand the cropped hidden map by accumulation, allowing repeated indices.
    hidden = np.zeros((len(b), len(x)))
    for pos, col in enumerate(crop):
        hidden[:, col] += w[:, pos]
    pre = w @ (mu - x)[crop] + b
    exact, u, lower = upper_bounds(ix, walls, goals, mu, energy, hidden, pre,
                                   output, bias, cert, row)
    close(exact, selection["joint_upper"], "Exact exclusion", atol=1e-7)
    require(ties["margin"] < exact + 1e-7 and exact < -0.001, "Missing exact exclusion")
    y, z = inspect(table), inspect(joint)
    for prefix, observed in (("", y), ("joint_", z)):
        for field in ("margin", "rms", "residual", "slack"):
            close(observed[field], row[prefix + field], prefix + field)
        require(observed["margin"] > 0.001 and observed["rms"] >= lower,
                "Inconsistent verified upper bound")
    return dict(source=int(row["source"]), seed=int(row["seed"]), m=m, n=len(goals),
                original_margin=orig, ties_margin=ties["margin"], labels_margin=labels["margin"],
                unrestricted_margin=unrestricted["margin"], exact_upper=exact,
                min_reference_gap=np.min(abs(gap)), lower=lower, U=u, rms=y["rms"],
                margin=y["margin"], slack=y["slack"], joint_rms=z["rms"],
                joint_margin=z["margin"], joint_slack=z["slack"],
                worst_mean_error=max(y["mean_error"], z["mean_error"]),
                worst_residual=max(y["residual"], z["residual"]))


def collect(panel, folder, original):
    data = load_archive(panel / "inputs.npz")
    rows, solutions = solution_files(folder, original)
    count, queries, base, fits = ((208, 69443, 501, 24) if original else
                                  (131, 48380, 1001, 12))
    require(len(rows) == count and len(set(data["source"])) == 128, "Panel size")
    require(list(data["seeds"]) == list(range(base, base + fits)), "Panel seeds")
    total = sum(int(r["m"]) for r in rows)
    for key in ("labels", "winners"):
        arr = solutions[key]
        require(arr.shape == (total, 200) and arr.dtype == np.float64 and
                np.isfinite(arr).all(), "Forecast array")
    records, menus, offset = [], set(), 0
    for shard in range(8):
        cs = load_archive(panel / f"shard{shard}.npz")
        selected = read_csv(panel / f"shard{shard}.csv")
        cursor = 0
        for k, s in enumerate(selected):
            i, j = int(s["idx"]), int(s["seed"]) - base
            key = int(s["source"]), int(s["seed"])
            require(i == shard + 8 * (k // fits) and j == k % fits and
                    key[0] == data["source"][i] and key not in menus, "Panel index")
            menus.add(key)
            m = int(s["m"])
            section = slice(cursor, cursor + m)
            cursor += m
            flag = (cs["ties"][k].any() and cs["unrestricted"][k].any() and
                    float(s["original"]) > 0.001 and float(s["head_only"]) > 0.001 and
                    float(s["joint_upper"]) < -0.001)
            require(int(flag) == int(s["label_conflict"]), "Selection predicate")
            if not flag:
                continue
            row = rows[len(records)]
            require((int(row["source"]), int(row["seed"])) == key, "Solution order")
            cert = tuple(cs[name][section] for name in ("v", "s", "A")) + (cs["lam"][k],)
            span = slice(offset, offset + m)
            try:
                entry = verify_case(data, i, j, cs, k, s, cert, row,
                                    solutions["labels"][span], solutions["winners"][span])
            except Exception as exc:
                raise ValueError(f"Failed on layout {key[0]}, fit {key[1]}") from exc
            records.append(entry)
            offset += m
        require(cursor == len(cs["v"]), "Certificate alignment")
    require(len(menus) == 128 * fits and len(records) == count and offset == total and
            sum(r["n"] for r in records) == queries, "Incomplete sweep")
    return records


def summarize(records):
    for eps in (0.0001, 0.001, 0.01, 0.1):
        stats = {"tolerance": eps}
        for key, matches in (
            ("excluded", lambda r: r["lower"] > eps),
            ("labels", lambda r: r["rms"] <= eps),
            ("already_safe", lambda r: r["rms"] <= eps and r["slack"] > 1e-8),
            ("joint", lambda r: r["joint_rms"] <= eps and r["joint_slack"] > 1e-8),
        ):
            rows = list(filter(matches, records))
            stats[key] = len(rows)
            stats[key + "_layouts"] = len({r["source"] for r in rows})
            stats[key + "_fits"] = len({r["seed"] for r in rows})
        stats["labels_open"] = len(records) - stats["excluded"] - stats["labels"]
        stats["joint_open"] = len(records) - stats["excluded"] - stats["joint"]
        yield stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", required=True, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--out", type=Path, help="Results from sweep.py on valid/007")
    group.add_argument("--original", type=Path, help="Prior valid/006 approx directory")
    parser.add_argument("--export", type=Path, help="New directory for control and count CSVs")
    args = parser.parse_args()
    records = collect(args.panel, args.out or args.original, args.original is not None)
    counts = list(summarize(records))
    print("Verified", len(records), "cases over", len({r["source"] for r in records}),
          "layouts and", len({r["seed"] for r in records}), "fits")
    for col in ("rms", "joint_rms", "margin", "joint_margin", "joint_slack",
                "min_reference_gap", "worst_mean_error", "worst_residual"):
        vals = [r[col] for r in records]
        print(col, "min", min(vals), "median", np.median(vals), "max", max(vals))
    for stats in counts:
        print(stats)
    if args.export:
        args.export.mkdir(parents=True, exist_ok=False)
        for name, results in (("controls", records), ("counts", counts)):
            with (args.export / f"{name}.csv").open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(results[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(results)


if __name__ == "__main__":
    main()
