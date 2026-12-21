"""Replay every locked test prediction from actual model inputs and compare to recorded scores."""
from data7 import *
from cuelattice import CueLattice,OUT
from evaluate7 import score
def run(tag):
    model=CueLattice(tag)
    x=tokens(tag,'test').reshape(-1,41)
    with np.load(OUT/(tag+'-scores.npz')) as f:truth=f['CueLattice'].reshape(-1,2)
    deltas=[]
    for k in range(8,41):
        rows=x[k-8::33]
        expected=truth[k-8::33]
        p=np.concatenate([model.forward(part[:,40-k:40]) for part in np.split(rows,4)])
        actual=score(p,rows[:,40])
        np.testing.assert_array_equal(actual[:,1],expected[:,1])
        np.testing.assert_allclose(actual[:,0],expected[:,0],atol=.0001,rtol=.00001)
        deltas.append(float(abs(actual[:,0]-expected[:,0]).max()))
    return dict(tag=tag,count=len(x),max_loss_difference=max(deltas),top1_mismatches=0)
if __name__=='__main__':
    results=[]
    for t in ('s','l'):
        results.append(run(t))
        print(results[-1],flush=True)
    (OUT/'replay.json').write_text(json.dumps(results,indent=2))
