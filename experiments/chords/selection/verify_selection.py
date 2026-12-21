"""Read saved rows, cross-check counts and compare against the original runs."""
from pathlib import Path
from statistics import median
import json
import sys

HERE = Path(__file__).resolve().parent
MODES = ('previous','height','support','product')


def require(condition, label):
    if not condition:
        raise ValueError(label)


def read(path, count):
    records = list(map(json.loads, path.read_text().splitlines()))
    require(len(records)==count, path)
    return records


def summarize(label, rows):
    print(label, len(rows), 'panels')
    for mode in MODES:
        effect, control, paired, reference = (median(row[mode][k] for row in rows)
                                             for k in ('excess','control','paired','reference'))
        wins = sum(r[mode]['excess']>r['previous']['excess']+1e-12 for r in rows)
        cuts = sum(r[mode]['control']<r['previous']['control']-1e-12 for r in rows)
        print(f'  {mode}  score {100*effect:.5f} pp  control {control:.5%}  raw {paired:.5%}  '
              f'reference {reference:.5%}  higher score {wins}  less drift {cuts}')


def verify(root):
    rows = read(root/'comparisons.jsonl', 52)+read(root/'books.jsonl',16)
    require(len({r['panel'] for r in rows}) == 68, 'duplicate panel')
    parent = read(HERE.parent/'equalized.jsonl', 40)
    index = {i['panel']:i['gated_kernel'] for i in parent}
    require(set(index) == {r['panel'] for r in rows if r['population'] in ('refit','delay')},
            'missing prior comparison')
    for r in rows:
        require(r['pairs'] == 64 and r['controls'] > 0, 'empty comparison')
        if r['panel'] in index:
            for k in ('paired','angular','excess','control'):
                require(abs(r['previous'][k]-index[r['panel']][k])<1e-9, 'prior replay')
        for m in MODES:
            v = r[m]
            require(abs(v['excess']-v['angular']+v['mismatched'])<1e-10, 'score')
            require(0 <= v['active'] <= 2*r['pairs']+r['controls'], 'activity')
            require(0 <= max(v['control'], v['reference'], v['worst']) <= .005+1e-10, 'drift')
    for label, expected in [('refit',24),('delay',16),('reserve',12),('by_book',16)]:
        subset = [r for r in rows if r['population']==label]
        require(len(subset)==expected, label)
        summarize(label, subset)
        if label in ('refit','reserve'):
            summarize(label+' lag one', [r for r in subset if r['panel'].endswith('-1')])
    old = read(HERE.parent/'gate-retention.jsonl',4)
    for mode in ('product','height','previous'):
        records = old if mode=='previous' else read(root/(mode+'.jsonl'),4)
        for i, tag in [(0,'s'),(2,'l')]:
            a,b = records[i:i+2]
            require(a['tag']==b['tag']==tag, 'order')
            pred, gen = a['retention'], b['completion']
            if mode=='previous':
                pred, gen = pred['gated'], gen['gated']
            else:
                for rec in (a,b):
                    require(rec.get('mode','product')==mode, 'mode')
                    require(0<rec['active']<=rec['rows'] and rec['worst']<=.005+1e-10, 'runtime')
            q = gen['decision']['categories']['two tokens']
            kept = q['stock_correct']-len(q['lost'])
            require(pred['tokens']==12288 and q['cases']==1024, 'sizes')
            require(pred['before']==old[i]['retention']['gated']['before'], 'stock')
            require(pred['before']-pred['lost']+pred['gained']==pred['after'], 'token totals')
            require(kept+len(q['gained'])==q['edited_correct'], 'completion totals')
            print(mode, tag, 'lost', pred['lost'], 'gained', pred['gained'],
                  'changed', pred['changed'], 'mean KL', pred['mean_kl'],
                  'completions retained', kept, 'of', q['stock_correct'])


if __name__=='__main__':
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else HERE)
