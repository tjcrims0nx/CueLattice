"""Reconcile Qwen answers and summary counts without a model download."""
import json
from math import isfinite
from pathlib import Path
from statistics import median
import sys


def verify(report):
    if (report['model'] != 'Qwen/Qwen2.5-1.5B-Instruct'
            or report['revision'] != '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'
            or report['layer'] != 1):
        raise ValueError('Unexpected model or projection')
    tasks = set(report) & {'arithmetic','recall'}
    if len(tasks)!=1:
        raise ValueError('Ambiguous task')
    task = tasks.pop()
    if task=='arithmetic':
        probes = report['projection']
        if [p['lag'] for p in probes] != list(range(1,12)):
            raise ValueError('Incomplete offsets')
        labels = [15+(a+b+34)%10 for a in range(8) for b in range(8)]
    else:
        probes = []
        labels = [15+(7*i+3)%10 for i in range(64)]
    t = report['traces']
    expected, guesses = t['expected'], t['predictions']
    if expected != labels:
        raise ValueError('Incorrect Qwen digit labels')
    summary = {}
    for label in ('stock','product','temporal'):
        ids = guesses[label]
        if len(ids)!=64 or any(type(i)!=int or not 0<=i<151936 for i in ids):
            raise ValueError('Invalid prediction array')
        cases = list(zip(guesses['stock'],ids,expected,strict=True))
        counts = dict(n=len(cases),correct=sum(y==z for _,y,z in cases),
                      lost=sum(x==z!=y for x,y,z in cases),gained=sum(x!=z==y for x,y,z in cases),
                      changed=sum(x!=y for x,y,_ in cases))
        if report[task][label]!=counts:
            raise ValueError('Answer counts disagree')
        summary[label] = counts
        if label=='stock':
            continue
        rows, shift = t['changed_rows'][label], t['max_logit_difference'][label]
        if (len(rows)!=64 or len(shift)!=64 or any(type(n)!=int or n<0 for n in rows)
                or any(not isfinite(v) or v<0 for v in shift)):
            raise ValueError('Invalid activation or logit trace')
        for (x,y,_),n,v in zip(cases,rows,shift):
            if (not n and v) or (not v and x!=y):
                raise ValueError('Output changed without upstream change')
        for item in probes:
            p = item[label]
            if (not all(map(isfinite,p.values())) or not 0<=p['control']<=p['worst']+1e-10
                    or abs(p['angular']-p['mismatched']-p['excess'])>1e-10):
                raise ValueError('Invalid projection summary')
        delayed = [p[label]['excess'] for p in probes if p['lag'] in (3,5,6,7,8,9,10,11)]
        summary[label] = dict(counts, edited_prompts=sum(n>0 for n in rows),
                              shifted_prompts=sum(v>0 for v in shift),
                              delayed_pp=100*median(delayed) if delayed else None)
    return summary


if __name__=='__main__':
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('qwen-results.json')
    print(json.dumps(verify(json.loads(path.read_text())),indent=2))
