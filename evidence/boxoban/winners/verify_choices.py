"""Check valid/007 selection, controls and decision witnesses using NumPy.

This reads the certified upper bounds from the shard CSVs. Run check.py in
this directory as well to reconstruct those bounds from the stored duals.
No fitted network, optimizer or regenerated examples are needed.
"""
import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
TOL = 1e-7


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read(stem):
    with (ROOT / (stem + ".csv")).open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with np.load(ROOT / (stem + ".npz"), allow_pickle=False) as z:
        return rows, dict(z)


def tables(prefix):
    out = {}
    for part in range(4):
        rows, data = read(prefix + str(part))
        for row in rows:
            a = int(row["a"])
            require(a not in out, (prefix, "duplicate", a))
            out[a] = row, data.pop(str(a))
        require(not data, (prefix, "extra tables", part))
    require(set(out) == set(range(131)), (prefix, "incomplete"))
    return out


def main():
    with np.load(ROOT / "inputs.npz", allow_pickle=False) as z:
        d = dict(z)
    win, slack = tables("win"), tables("slack")
    ids = {(int(r["i"]), int(r["seed"])): a for a, (r, _) in win.items()}
    require(len(ids) == len(win), "duplicate selection")
    cases, seen = {}, set()
    counts = {k: np.zeros(3, dtype=int) for k in ("excluded", "compatible", "unresolved")}
    minima, ratios = [], []
    for part in range(8):
        rows, data = read("shard" + str(part))
        for n, row in enumerate(rows):
            i, seed = int(row["idx"]), int(row["seed"])
            key = (i, seed)
            require(0 <= i < 128 and key not in seen, key)
            seen.add(key)
            j, = np.flatnonzero(d["seeds"] == seed)
            walls = d["x"][i, 0].astype(bool)
            x = d["x"][i, 1:].ravel().astype(float)
            g = d["goals"][slice(*d["offsets"][i:i+2])].astype(float)
            holds = (d["truth"][i] == x).all(axis=1)
            ix = np.flatnonzero(holds)
            m = len(ix)
            require((int(row["source"]), int(row["m"]), int(row["goals"])) ==
                    (d["source"][i], m, len(g)), key)
            require(m in (2, 3) and len(np.unique(d["truth"][i, ~holds], axis=0)) == 4-m, key)
            p = d["p"][j, i].astype(float)
            t = p[holds]
            mu = t.mean(axis=0)
            energy = np.sum((t-mu)**2)
            w, b, v, c = [d["read."+s][j].astype(float)
                          for s in ("0.weight", "0.bias", "2.weight", "2.bias")]

            def costs(q):
                return ((q[:, None] - g)**2).sum(axis=2)

            def logits(q):
                h = (q-x)[:, d["crop"][i]] @ w.T + b
                return np.maximum(0, h) @ v.T + c

            def margin(q):
                y = logits(q)
                best = y[np.arange(m), ix]
                y[np.arange(m), ix] = -np.inf
                return (best - y.max(axis=1)).min()

            original = costs(t)
            h = original.mean(axis=0)
            rival = costs(p[~holds]).min(axis=0)
            gap = h - rival

            def check(q, floor=True, tied=False, outputs=False):
                u = q-mu
                require(q.shape == t.shape and np.linalg.norm(u.mean(0)) < TOL
                        and abs(np.sum(u*u)-energy) < TOL, (key, "moments"))
                if floor:
                    u = u.reshape(m, 2, 100)
                    require(abs(u[:, :, walls]).max() < TOL and abs(u.sum(2)).max() < TOL,
                            (key, "walls or counts"))
                s = costs(q)
                err = abs((s if tied else s.mean(0))-h).max()
                require(err < TOL, (key, "cost", err))
                if outputs:
                    require(np.linalg.norm(logits(q)-logits(t)) < TOL, (key, "decoder"))
                return s

            def close(r, **metrics):
                for k, value in metrics.items():
                    require(abs(float(r[k])-value) < TOL, (key, k, r[k], value))

            tie, labels, head, free = [data[k][n, :m] for k in
                                       ("ties", "labels", "head", "unrestricted")]
            check(labels)
            label_margin = margin(labels)
            if head.any():
                check(head, outputs=True)
                label_margin = max(label_margin, margin(head))
            if tie.any():
                check(tie, tied=True)
            if free.any():
                check(free, floor=False, tied=True, outputs=True)
            tied_margin = margin(tie) if tie.any() else -999
            close(row, original=margin(t), head_only=label_margin, tied_margin=tied_margin,
                  raw_joint=int(free.any()), score_only=int(tie.any()))
            passed = tie.any() and free.any() and min(margin(t), label_margin) > .001
            excluded = passed and float(row["joint_upper"]) < -.001
            close(row, separate=int(passed), label_conflict=int(excluded))
            if not passed:
                continue
            require(np.min(abs(gap)) > 1e-8, (key, "pooled tie"))
            mismatch = (original.min(0) < rival) != (gap < 0)
            group = "excluded" if excluded else "compatible" if tied_margin > .001 else "unresolved"
            counts[group] += (1, len(g), mismatch.sum())
            if not excluded:
                continue
            require(tied_margin < -.001, (key, "inconsistent exclusion"))
            cases[key] = not mismatch.any()
            a = ids[key]
            meta, q = win[a]
            record, q2 = slack[a]
            close(meta, source=d["source"][i], m=m, goals=len(g), wins=(gap < 0).sum(),
                  nearest=abs(gap).min())
            for table in (q, q2):
                s = check(table)
                signed = (s-rival)*np.sign(gap)
                require(margin(table) > .001 and signed.min() > 1e-8, (key, "unsafe"))
                minima.append((margin(table), signed.min(), abs(s.mean(0)-h).max()))
                if table is q:
                    close(meta, slack=signed.min(), margin=margin(q), num_unsafe=0,
                          full_flips=0, rms=np.sqrt(np.mean((s-h)**2)),
                          untied=np.sqrt(np.mean((original-h)**2)))
            # The slack archive stores the final candidate for each menu.
            ratio = ((s-rival)/gap).min()
            close(record, **{"0.99": ratio})
            ratios.append(ratio)

    require(len(seen) == 1536 and set(cases) == set(ids), "panel coverage")
    require([v[0] for v in counts.values()] == [131, 513, 486], counts)
    require(tuple(counts["excluded"][1:]) == (48380, 4662), "conflict queries")
    require(tuple(counts["compatible"][1:]) == (90181, 14183), "compatible queries")
    require(sum(cases.values()) == 27, "raw overlap")
    fractions = [sum(np.array(ratios) >= r) for r in (.5, .9, .99)]
    require(fractions == [131, 124, 64], fractions)
    print(f"{len(seen)} layout-fit pairs, {sum(v[0] for v in counts.values())} passed controls")
    for group, (total, goals, changes) in counts.items():
        print(f"{group}: {total} pairs, raw vs pooled differences on {changes}/{goals} goals")
    print(f"All deletions, pooled policy {len(cases)}, raw policy {sum(cases.values())}")
    print("Gap fractions >= .50, .90, .99:", *fractions)
    margins, gaps, errors = np.array(minima).T
    print(f"Min label margin {min(margins):.10g}, min signed gap {min(gaps):.10g}, "
          f"max mean cost error {max(errors):.4g}")


if __name__ == "__main__":
    main()
