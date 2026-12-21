"""Verify basic consistency and recompute the main comparisons from saved rows."""
import json
import math
from pathlib import Path
from statistics import median
import sys

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(name, count):
    rows = [json.loads(line) for line in (ROOT / (name+'.jsonl')).read_text().splitlines()]
    check(len(rows) == count, name)
    if 'panel' in rows[0]:
        check(len({r['panel'] for r in rows}) == count, name)
    return rows


def verify():
    main = read('bounds', 18)
    words = read('word-bounds', 6)
    cross = read('transfer-chord', 4)
    variants = read('components', 24)
    for a, b in zip(main + words, variants, strict=True):
        check(a['panel'] == b['panel'], 'panel order')
        for first, second in [('direction', 'direction'), ('arc', 'both'), ('fixed', 'fixed')]:
            for key, value in b[second].items():
                check(math.isclose(value, a[first][key], abs_tol=1e-10), 'component mismatch')
    for title, rows in [('punctuation', main), ('words', words), ('combined', main+words),
                        ('changed lag', cross)]:
        print(title, len(rows), 'panels', sum(i['rows'] for i in rows), 'rows')
        for method in ('direction', 'fixed', 'kernel', 'simple_clip', 'arc', 'clipped'):
            effects = [r[method]['paired'] for r in rows]
            wins = sum(r['direction']['paired'] > r[method]['paired'] for r in rows)
            worst = max(r[method]['worst'] for r in rows)
            err = max(r[method]['composition'] for r in rows)
            check(worst <= .005+1e-10, 'relative drift')
            if method in ('direction', 'fixed', 'arc'):
                check(err < 1e-9, 'composition')
            print(f'  {method:12} median {median(effects):.5%}  direction wins {wins}  '
                  f'max drift {worst:.6%}  split error {err:.4g}')
    for name, count in [('chords', 18), ('refit', 6)]:
        records = read(name, count)
        print(name, 'aggregate budget met', sum(r['chord']['within_budget'] for r in records))
    algebra = read('algebra', 18)
    check(max(max(r['errors'].values()) for r in algebra) < 1e-9, 'algebra')
    print('beats median mismatched fit', sum(r['paired'] > median(t['paired'] for t in r['shifted_pairs'])
                                            for r in algebra))
    timing = read('trajectories', 42)
    for mode in ('one', 'interleaved', 'averaged'):
        held = [r for r in timing if r['mode'] == mode and r['lag'] in (3, 5, 6, 7)]
        check(len(held) == 8, 'missing lag')
        print('Timing', mode, 'median on held delays', median(r['direction']['paired'] for r in held))
    fits = read('specificity', 24)
    delayed = read('distance-check', 16)
    matched = read('equalized', 40)
    for base, result in zip(main+words, fits, strict=True):
        check(base['panel'] == result['panel'], 'fit mismatch')
        for method in ('direction', 'kernel'):
            check(abs(base[method]['paired']-result[method]['paired']) < 1e-10, 'inconsistent effect')
    for base, result in zip(fits+delayed, matched, strict=True):
        check(base['panel'] == result['panel'], 'matched panel')
        check(abs(base['scale']['paired']-.005) < 1e-10 and abs(base['scale']['excess']) < 1e-10,
              'scaling control')
        for method in ('direction', 'radial', 'kernel'):
            check(base[method]['worst'] <= .005+1e-10, 'output drift')
            check(abs(result[method]['control']-result['kernel']['control']) < 1e-10, 'unequal drift')
            for sample in (base, result):
                t = sample[method]
                check(abs(t['excess']-t['angular']+t['mismatched']) < 1e-10, 'excess')
    for name, group in [('refit', fits), ('transfer', delayed), ('equal refit', matched[:24]),
                        ('equal transfer', matched[24:])]:
        print(name)
        for method in ('direction', 'radial', 'kernel'):
            excess = median(r[method]['excess'] for r in group)
            print(method, f'{100*excess:.5f} pp', 'wins over kernel',
                  sum(r[method]['excess'] > r['kernel']['excess'] for r in group))
    for base, group in [(fits, matched[:24]), (delayed, matched[24:])]:
        print('Gate only', sum(r['gate_rows'] for r in group), 'of', sum(r['rows'] for r in group),
              'rows active, median', median(i['gated_kernel']['excess'] for i in group),
              'wins over ungated', sum(a['gated_kernel']['excess'] > b['kernel']['excess']
                                         for a, b in zip(group, base, strict=True)))
    gate_rows = read('gate-retention', 4)
    for i, tag in [(0, 's'), (2, 'l')]:
        first, second = gate_rows[i:i+2]
        check(first['tag'] == second['tag'] == tag, 'gate model order')
        for name in ('gated', 'kernel'):
            pred, gen = first['retention'][name], second['completion'][name]
            check(max(first['worst'][name], second['worst'][name]) <= .005+1e-10, 'gate drift')
            check(pred['before']-pred['lost']+pred['gained'] == pred['after'], 'gate token count')
            q = gen['decision']['categories']['two tokens']
            kept = q['stock_correct']-len(q['lost'])
            check(q['cases'] == 1024 and pred['tokens'] == 12288, 'gate sample')
            check(kept+len(q['gained']) == q['edited_correct'], 'gate completions')
            print(tag, name, 'lost', pred['lost'], 'gained', pred['gained'], 'retained', kept,
                  'of', q['stock_correct'])
    for file in ('chord-retention', 'bounded-retention', 'direction-retention', 'radial-retention'):
        rows = read(file, 4)
        for tag in ('s', 'l'):
            pair = [r for r in rows if r['tag'] == tag]
            check(len(pair) == 2, 'missing model')
            pred, gen = pair[0]['retention'], pair[1]['completion']
            if file == 'chord-retention':
                pred, gen = pred['chord'], gen['chord']
            else:
                check(all(r['worst'] <= .005+1e-10 and r['rows'] > 0 for r in pair), 'runtime bound')
                check(all(r.get('variant', 'bounded') == file.split('-')[0] for r in pair),
                      'wrong variant')
            result = gen['decision']['categories']['two tokens']
            check(pred['before'] - pred['lost'] + pred['gained'] == pred['after'], 'token totals')
            check(result['stock_correct'] - len(result['lost']) + len(result['gained'])
                  == result['edited_correct'], 'completion totals')
            check(pred['tokens'] == 12288 and result['cases'] == 1024, 'evaluation size')
            print(file, tag, 'lost', pred['lost'], 'gained', pred['gained'],
                  'completions retained', result['stock_correct']-len(result['lost']),
                  'of', result['stock_correct'], 'changed', gen['changed'])


if __name__ == '__main__':
    verify()
