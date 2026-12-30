"""Exploratory matching and layout weighting checks using saved fit summaries."""
import csv
from fractions import Fraction
from functools import cache
from pathlib import Path
HERE = Path(__file__).resolve().parent

def load_rows(name):
    with (HERE/name).open(encoding='utf-8-sig',newline='') as f:
        return [r for r in csv.DictReader(f) if r['architecture']=='FiLM' and r['rule']=='step']

def bounds(caliper, base, recovery):
    """Optimize size, then retain all possible assignments irrespective of gaps."""
    @cache
    def visit(index, mask):
        if index == len(base):
            return 0, 0, 0, 1
        answers=[visit(index+1, mask)]
        row=base[index]
        for j, alt in enumerate(recovery):
            if mask & (1<<j):
                continue
            gap=abs(int(alt['validation_hits'])-int(row['validation_hits']))
            if 100*gap > caliper*int(row['validation_goals']):
                continue
            n,low,high,count=visit(index+1, mask | (1<<j))
            excess=int(alt['change'])-int(row['change'])
            answers.append((n+1,low+excess,high+excess,count))
        size=max(x[0] for x in answers)
        retained=[x for x in answers if x[0]==size]
        return size,min(x[1] for x in retained),max(x[2] for x in retained),sum(x[3] for x in retained)
    return visit(0,0)

def main():
    fits=load_rows('fits.csv')
    assert {int(r['validation_goals']) for r in fits}=={909}
    assert {int(r['goals']) for r in fits}=={830}
    arms=[[r for r in fits if r['arm']==a] for a in ('base','recover')]
    assert all(len(a)==12 for a in arms)
    print('Caliper (pp), pairs, assignments, excess changes, percentage points')
    for caliper in (2,3,4,5,6,7,10):
        n,low,high,count=bounds(caliper,*arms)
        print(caliper,n,count,(low,high),tuple(round(100*x/(n*830),3) for x in (low,high)))
        if caliper == 5:
            assert (n,low,high,count)==(8,394,404,4)
    layout=[r for r in load_rows('layouts.csv') if r['sample']=='matched']
    diff=[Fraction(int(r['recover_change'])-int(r['base_change']),int(r['goals'])*int(r['pairs'])) for r in layout]
    signs=(sum(x>0 for x in diff),sum(x==0 for x in diff),sum(x<0 for x in diff))
    equal_weight=float(100*sum(diff)/len(diff))
    assert signs==(96,12,20) and round(equal_weight,2)==5.22
    print("Layout signs (+,0,-)",signs,"equal-weight pp",equal_weight)

if __name__=="__main__":
    main()
