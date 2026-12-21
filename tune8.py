"""Refine the penalty locally. Stop after two gains below 0.001 nat or four rounds."""
from fit8 import ROOT, CueLattice, design, objective, minimize, np, json

def tune(tag):
    path = ROOT/'models'/(tag+'-rank.json')
    data = json.loads(path.read_text())
    if 'rounds' in data:
        raise ValueError('Run fit8.py first to reproduce the coarse grid')
    width = data['width']
    if not width:
        return
    m = CueLattice(tag)
    dev = design(m,tag,'dev')
    score = objective(design(m,tag,'select'),width,0)
    rounds = []
    for i in range(4):
        start = data['loss']
        center = data['reg']
        factor = 10**(1/(2**(i+1)))
        for reg in (center/factor,center*factor):
            fit = minimize(objective(dev,width,reg),np.array(data['weights']),jac=True,
                           method='L-BFGS-B',options=dict(ftol=1e-10,maxiter=800))
            if not fit.success:
                raise ArithmeticError(fit.message)
            result = dict(width=width,reg=reg,loss=score(fit.x)[0])
            data['search'].append(result)
            if result['loss'] < data['loss']:
                data.update(result,weights=fit.x.tolist())
        rounds.append(start-data['loss'])
        print(tag,rounds,flush=True)
        if len(rounds)>=2 and max(rounds[-2:])<.001:
            break
    path.write_text(json.dumps(dict(data,rounds=rounds),indent=2)+'\n')

if __name__ == '__main__':
    for tag in 'sl':
        tune(tag)
