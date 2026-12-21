"""Show the most likely next tokens from a user-supplied passage."""
import argparse
import json
from rank8 import Calibrated
from cuelattice import CueLattice


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text')
    parser.add_argument('--model', choices=['260K', '15M'], default='260K')
    parser.add_argument('--length', type=int)
    parser.add_argument('--top', type=int, default=5, choices=range(1, 65), metavar='1..64')
    parser.add_argument('--json', action='store_true', help='Print machine-readable predictions')
    parser.add_argument('--legacy', action='store_true', help='Run the original v0.7 router')
    args = parser.parse_args()
    cls = CueLattice if args.legacy else Calibrated
    try:
        model = cls('s' if args.model == '260K' else 'l')
    except FileNotFoundError as error:
        parser.error(f'{error}. For 15M, run python bootstrap.py first.')
    ids = model.net.encode(args.text)[1:]
    n = min(40, len(ids)) if args.length is None else args.length
    if not 8 <= n <= min(40, len(ids)):
        parser.error('Supply a longer passage or choose a length from 8 to 40')
    prob = model.forward([ids[-n:]])[0]
    items = [dict(id=int(idx), token=model.net.words[idx], probability=float(prob[idx]))
             for idx in prob.argsort()[-args.top:][::-1]]
    version = '0.7' if args.legacy else '0.8'
    if args.json:
        print(json.dumps(dict(version=version, model=args.model, context=n, predictions=items)))
    else:
        print('CueLattice', version, args.model, n, 'content tokens')
        for item in items:
            print(item['id'], repr(item['token']), item['probability'])


if __name__ == '__main__':
    main()
