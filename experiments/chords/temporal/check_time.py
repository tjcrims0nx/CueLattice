"""Verify saved comparisons without downloading weights."""
import json
from pathlib import Path
from statistics import median
import sys


def verify(root):
    rows = list(map(json.loads,(root/'panels.jsonl').read_text().splitlines()))
    predictions = list(map(json.loads,(root/'predictions.jsonl').read_text().splitlines()))
    if len(rows)!=36 or len({i['panel'] for i in rows})!=36 or len(predictions)!=4:
        raise ValueError('Incomplete evidence')
    for group,n in [('first',4),('delay',16),('extra',16)]:
        g = [r for r in rows if r['group']==group]
        if len(g)!=n:
            raise ValueError('Wrong group size')
        print(group,n)
        for m in ('temporal','product','original','repeat','prior_only','period','first_only'):
            for r in g:
                v = r[m]
                if not (0<=v['worst']<=.005+1e-10 and abs(v['angular']-v['mismatched']-v['excess'])<1e-10):
                    raise ValueError('Inconsistent result')
            print(m,'score pp', round(100*median(i[m]['excess'] for i in g),5),
                  'drift %',round(100*median(i[m]['control'] for i in g),5),
                  'temporal wins',sum(i['temporal']['excess']>i[m]['excess'] for i in g))
    for i,tag in [(0,'s'),(2,'l')]:
        a,b = predictions[i:i+2]
        if not all(r['tag']==tag and 0<r['active']<=r['rows'] and r['worst']<=.005+1e-10 for r in (a,b)):
            raise ValueError('Invalid runtime measurement')
        p = a['retention']
        q = b['completion']['decision']['categories']['two tokens']
        if (p['tokens']!=12288 or p['before']+p['gained']-p['lost']!=p['after']
                or q['cases']!=1024 or q['stock_correct']-len(q['lost'])+len(q['gained'])!=q['edited_correct']):
            raise ValueError('Inconsistent counts')
        print(tag,p['before'],p['after'],'lost',p['lost'],'kept',q['stock_correct']-len(q['lost']))


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
