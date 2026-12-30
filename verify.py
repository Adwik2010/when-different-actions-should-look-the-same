"""Run the release checks offline. Do not use optimized Python."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent

def run(*args):
    print("\n>>> python -B",*args,flush=True)
    subprocess.run([sys.executable,"-B",*args],cwd=ROOT,check=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--networks',action='store_true',help='also replay every validation and test score with PyTorch')
    parser.add_argument('--checksums-only',action='store_true',help='only verify file integrity')
    args=parser.parse_args()
    if not __debug__:
        raise SystemExit('Rerun without -O or PYTHONOPTIMIZE so numerical assertions are active.')
    for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[key]='1'
    lines=(ROOT/'SHA256SUMS').read_text(encoding='utf-8').splitlines()
    for line in lines:
        digest,name=line.split('  ',1)
        file=(ROOT/name).resolve()
        if not file.is_relative_to(ROOT) or hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
            raise SystemExit(f'Checksum mismatch: {name}')
    print(f'{len(lines)} recorded files match the release.',flush=True)
    if args.checksums_only:
        return
    run('-m','unittest','discover','-s','audit')
    run('evidence/recount.py')
    box='evidence/boxoban/'
    for panel in ('fresh','winners'):
        run(box+panel+'/check.py')
    run(box+'winners/verify_choices.py')
    run(box+'tolerance/verify.py','--panel',box+'fresh','--original',box+'approx')
    run(box+'tolerance/verify.py','--panel',box+'winners','--out',box+'tolerance/results')
    run('evidence/matched/check.py')
    run('evidence/matched/sensitivity.py')
    if args.networks:
        run('evidence/matched/replay.py','--workers','2')
    print('All requested checks passed.')

if __name__=='__main__':
    main()
