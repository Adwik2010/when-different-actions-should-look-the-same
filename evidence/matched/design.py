"""Panel construction, integrity checks and optimal validation matching."""
from functools import cache
from hashlib import sha256
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = ('CNN', 'FiLM')
ARMS = ('base', 'recover')
RULES = ('full', 'step', 'dash', 'initial_step', 'initial_dash')
START = (1601, 1801)
FILES = [f'weights/{s}_{a}.npz' for first in START for s in range(first, first+12) for a in ARMS]


def digest(name):
    return sha256((HERE / name).read_bytes()).hexdigest()


def lock():
    plan = digest('PLAN.md')
    assert plan == (HERE / 'PLAN.sha256').read_text().split()[0]
    assert digest('weights.sha256') in (HERE / 'PLAN.md').read_text()
    manifest = ''.join(f'{digest(name)}  {name}\n' for name in FILES)
    assert manifest == (HERE / 'weights.sha256').read_text()
    return plan


def wall_key(w):
    square = w.reshape(10, 10)
    return min(np.packbits(np.rot90(z, k)).tobytes()
               for z in (square, square.T) for k in range(4))


def transition(w):
    """Vectorized physical destinations indexed by current cell and command."""
    cell = np.arange(100)[:, None]
    direction = np.array([-10, 10, -1, 1] * 2)
    valid = np.where(w[:, None], 0, cell + direction)
    first = np.where(w[valid], cell, valid)
    second = np.where((first != cell) & (np.arange(8) >= 4), first + direction, first)
    return np.where(w[second], first, second)


def draw(seed, count, seen, depth):
    rng = np.random.default_rng(seed)
    boards, trials, moves = [], [], []
    attempts = 0
    while len(boards) < count:
        attempts += 1
        wall = rng.random((10, 10)) < .28
        wall[[0, -1], :] = wall[:, [0, -1]] = True
        w = wall.ravel()
        free = np.flatnonzero(~w)
        if not len(free):
            continue
        s = rng.choice(free)
        h = wall_key(w)
        if h in seen:
            continue
        if depth:
            dest = transition(w)
            moving = (dest[s, :4] == dest[s, 4:]) & (dest[s, :4] != s)
            if moving.sum() < 2:
                continue
            visited = {int(s)}
            frontier = {int(s)}
            for _ in range(depth):
                frontier = set(dest[list(frontier)].ravel()) - visited
                visited |= frontier
            if len(frontier) < 2:
                continue
            trials.extend((len(boards), g) for g in sorted(frontier))
            moves.extend((len(boards), d) for d in np.flatnonzero(moving))
        seen.add(h)
        boards.append([w, np.arange(100) == s])
    out = dict(x=np.array(boards, dtype=np.float32), attempts=attempts)
    if depth:
        out['layout'], out['goal'] = np.array(trials).T
        out['moving'] = np.array(moves)
    return out


def exclusions():
    """Regenerate previous Dash wall patterns using their original seeds."""
    seen = set()
    for seed, count in [(811, 1000), (927, 200), (3943, 1000)]:
        walls = np.random.default_rng(seed).random((count, 10, 10)) < .28
        walls[:, [0, -1], :] = walls[:, :, [0, -1]] = True
        seen.update(wall_key(w) for w in walls)
    for seed, count, depth, expected in [
        (423701, 512, 0, 0), (423702, 128, 2, 927), (433890, 256, 2, 1758),
        (513087, 128, 3, 846), (617039, 128, 3, 914)
    ]:
        panel = draw(seed, count, seen, depth)
        assert len(panel.get('goal', [])) == expected
    return seen


def match(counts, n):
    """Exact assignment by dynamic programming over used recovery fits."""
    @cache
    def optimum(i, used):
        if i == len(counts):
            return (0, 0, ())
        choices = [optimum(i + 1, used)]
        for j in range(len(counts)):
            gap = abs(int(counts[i, 0]) - int(counts[j, 1]))
            if 20 * gap > n or (used >> j) & 1:
                continue
            neg_count, cost, pairs = optimum(i + 1, used | (1 << j))
            choices.append((neg_count - 1, cost + gap, ((i, j),) + pairs))
        return min(choices)
    return optimum(0, 0)[2]


def assignment(validation):
    hits = (validation['position'][..., 0, :, -1] == validation['goal']).sum(-1)
    n = len(validation['goal'])
    record = {'plan_sha256': lock(), 'validation_goals': n}
    for a, name in enumerate(ARCH):
        start = START[a]
        pairs = match(hits[a], n)
        record[name] = dict(
            hits={arm: {str(start+i): int(v) for i, v in enumerate(hits[a, :, j])}
                  for j, arm in enumerate(ARMS)},
            pairs=[[start+i, start+j] for i,j in pairs],
            unmatched={arm: [start+i for i in range(12) if not any(row[j]==i for row in pairs)]
                       for j,arm in enumerate(ARMS)})
    return record
