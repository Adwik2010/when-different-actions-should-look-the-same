"""Replay the 48 frozen networks. Generate in a clean copy or check every array."""
import argparse
import json
import os
for name in ('OPENBLAS', 'OMP', 'MKL'):
    os.environ[name + '_NUM_THREADS'] = '1'
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import torch
from torch import nn
from design import (ARCH, ARMS, RULES, FILES, HERE, lock, draw, exclusions,
                    assignment, transition, digest)
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)


class CNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2,16,3,padding=1),nn.ReLU(),
            nn.Conv2d(16,24,3,padding=1),nn.ReLU(),
            nn.Conv2d(24,16,1),nn.ReLU(),nn.Conv2d(16,8,1))
        self.read = nn.Sequential(nn.Linear(25,32),nn.ReLU(),nn.Linear(32,8))
        self.to(memory_format=torch.channels_last)

    def forward(self,x):
        delta = self.net(x.reshape(-1,2,10,10).contiguous(memory_format=torch.channels_last))
        return x[:,None,1:] + delta.reshape(len(x),8,1,100)


class FiLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(nn.Conv2d(2,12,3,padding=1),nn.ReLU(),
                                   nn.Conv2d(12,16,3,padding=1),nn.ReLU())
        self.scale = nn.Parameter(torch.empty(8,16))
        self.shift = nn.Parameter(torch.empty(8,16))
        self.projection = nn.Linear(16,1)
        self.read = nn.Sequential(nn.Linear(25,32),nn.ReLU(),nn.Linear(32,8))
        self.to(memory_format=torch.channels_last)

    def forward(self,x):
        z = self.trunk(x.reshape(-1,2,10,10).contiguous(memory_format=torch.channels_last))
        z = z.flatten(2).transpose(1,2)
        z = torch.relu(z[:,None] * self.scale[:,None] + self.shift[:,None])
        return x[:,None,1:] + self.projection(z).transpose(-1,-2)


def scores(net, x, layout, state, goal, horizon):
    # Exactly one forward tree for every distinct actual observation.
    ids, inv = np.unique(100*layout + state, return_inverse=True)
    board = x[ids//100].copy()
    board[:,1] = 0
    board[np.arange(len(ids)),1,ids%100] = 1
    features = torch.from_numpy(board)
    for t in range(horizon):
        pred = torch.cat([net(part) for part in features.split(256)])
        if t+1 < horizon:
            walls = features[:,None,:1].expand(-1,8,-1,-1)
            features = torch.cat([walls,pred],dim=2).flatten(0,1)
    p = pred.numpy().reshape(len(ids),-1,100).astype(np.float64)
    cost = (p*p).sum(-1)[inv] + 1 - 2*p[inv,:,goal]
    return cost.reshape(-1,8,8**(horizon-1)).min(-1)


@torch.no_grad()
def evaluate(task):
    k, panel, n_rules = task
    net = (CNN if k < 24 else FiLM)().eval()
    with np.load(HERE / FILES[k]) as weights:
        net.load_state_dict({name: torch.from_numpy(v) for name,v in weights.items()})
    x = panel['x']
    table = np.stack([transition(w.astype(bool)) for w in x[:,0]])
    m,d = panel['moving'].T
    pred = net(torch.from_numpy(x)).numpy()[:,:,0].astype(float)
    separation = ((pred[m,d] - pred[m,d+4])**2).sum(-1)
    row = np.tile(panel['layout'],n_rules)
    goal = np.tile(panel['goal'],n_rules)
    state = x[row,1].argmax(-1)
    records = []
    for h in (3,2,1):
        cost = scores(net,x,row,state,goal,h)
        assert np.isfinite(cost).all()
        dest = table[row,state]
        group = (dest[:,:,None] == dest[:,None,:]).argmax(2)
        index = np.broadcast_to(np.arange(8),cost.shape)
        ranks = np.lexsort((index,group,cost),axis=1)
        omit = np.zeros_like(dest,dtype=bool).reshape(n_rules,-1,8)
        if n_rules > 1:
            equal = (dest[:,:4] == dest[:,4:]).reshape(n_rules,-1,4)
            omit[1,:,4:] = equal[1]
            omit[2,:,:4] = equal[2]
            if h == 3:
                moving = (dest[:,:4] != state[:,None]).reshape(n_rules,-1,4)
                omit[3,:,4:] = equal[3] & moving[3]
                omit[4,:,:4] = equal[4] & moving[4]
        i = np.arange(len(row))
        first = (~omit.reshape(-1,8)[i[:,None],ranks]).argmax(1)
        action = ranks[i,first]
        state = dest[i,action]
        records.append((state.reshape(n_rules,-1),action.reshape(n_rules,-1),
                        ranks.reshape(n_rules,-1,8),cost.reshape(n_rules,-1,8)))
    out = dict(separation=separation)
    for label, values in zip(('position','action','order','cost'),zip(*records)):
        out[label] = np.stack(values,axis=2).astype(float if label=='cost' else np.uint8)
    return out


def collect(pool, panel, split, generate):
    n = 1 if split=='validation' else len(RULES)
    print(split,'draws',panel['attempts'],'goals',len(panel['goal']),flush=True)
    tasks = [(k,panel,n) for k in range(len(FILES))]
    runs = list(pool.map(evaluate,tasks))
    data = dict(panel, rules=RULES[:n], arms=ARMS, architectures=ARCH, plan_sha256=lock())
    for key in runs[0]:
        data[key] = np.stack([r[key] for r in runs]).reshape(2,12,2,*runs[0][key].shape)
    c = data.pop('cost')
    values, ids = np.unique(c.reshape(-1,8),axis=0,return_inverse=True)
    data['cost_values'] = values
    data['cost_rows'] = ids.reshape(c.shape[:-1]).astype(np.uint32)
    np.testing.assert_array_equal(values[data['cost_rows']],c)
    path = HERE/(split+'.npz')
    if generate:
        with path.open('xb') as f:
            np.savez_compressed(f,**data)
    with np.load(path) as f:
        assert set(data)==set(f.files)
        for key,v in data.items():
            np.testing.assert_array_equal(f[key],v,err_msg=key)
    print(split, 'verified',flush=True)
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--generate', action='store_true', help='Write in a fresh directory only')
    parser.add_argument('--workers', type=int, default=2, choices=(1,2,3))
    args = parser.parse_args()
    print(lock(),flush=True)
    seen = exclusions()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        validation = collect(pool, draw(786421,128,seen,3), 'validation', args.generate)
        records = assignment(validation)
        frozen = HERE/'matches.json'
        marker = HERE/'matches.sha256'
        if args.generate:
            with frozen.open('x',newline='\n') as f:
                f.write(json.dumps(records,indent=2)+'\n')
            with marker.open('x',newline='\n') as f:
                f.write(digest('matches.json')+'  matches.json\n')
        assert json.loads(frozen.read_text()) == records
        assert digest('matches.json') == marker.read_text().split()[0]
        print('matches',digest('matches.json'),flush=True)
        for arch in ARCH:
            print(arch,records[arch]['pairs'],flush=True)
        collect(pool, draw(786422,128,seen,3), 'test', args.generate)


if __name__ == '__main__':
    main()
