"""Small CUDA check on pinned Qwen2.5-1.5B-Instruct. No private data or API calls for inference."""
import json
import platform
from pathlib import Path
import sys
import time
import numpy as np
from temporal import TemporalChord
from specificity import metrics

MODEL = 'Qwen/Qwen2.5-1.5B-Instruct'
REV = '989aa7980e4cf806f80c7fef2b1adb7bc71aa306'


def paired_rows(tok, start):
    """Identical prefixes and continuations within each triple except one punctuation token."""
    def encode(s):
        return tok.encode(s, add_special_tokens=False)
    ids = [encode(c) for c in ('.', ',', ':')]
    if any(len(i)!=1 for i in ids) or len({i[0] for i in ids})!=3:
        raise ValueError('Need three distinct punctuation tokens')
    pairs, control = [], []
    verbs = ['sorted', 'marked', 'shelved', 'moved', 'packed', 'checked', 'counted', 'weighed']
    items = ['books', 'boxes', 'parcels', 'bags', 'crates', 'cards', 'letters', 'pencils']
    for i in range(start,start+64):
        task = f'In room {i+100} the team {verbs[i%8]} the {items[(i//8)%8]}'
        prefix = encode(task)
        suffix = encode(f' and put the final result on page {i+100} in the printed record for the new office')[:11]
        if len(suffix)!=11:
            raise ValueError('Short continuation')
        group = [(prefix+middle+suffix, len(prefix)) for middle in ids]
        pairs.extend(group[:2])
        control.append(group[2])
    return pairs + control


def questions(tok):
    result = []
    for a in range(8):
        for b in range(8):
            prompt = f'Give only one digit. What is the last digit of {a+11} + {b+23}?'
            ids = tok.apply_chat_template([dict(role='user',content=prompt)],
                                          tokenize=True,add_generation_prompt=True)
            answer = tok.encode(str((a+b+34)%10),add_special_tokens=False)
            if len(answer)!=1:
                raise ValueError('Non-single-token answer')
            result.append((ids,answer[0]))
    return result


def run():
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA device required')
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, trust_remote_code=False)
    net = AutoModelForCausalLM.from_pretrained(MODEL,revision=REV,trust_remote_code=False,
        torch_dtype=torch.float16,use_safetensors=True).to('cuda').eval()
    layer = net.model.layers[1].mlp.down_proj
    if layer.bias is not None:
        raise ValueError('Expected a bias-free projection')
    w = layer.weight.detach().float().cpu().numpy()
    report = dict(model=MODEL, revision=REV, python=platform.python_version(),
                  transformers=transformers.__version__, torch=str(torch.__version__),
                  device=torch.cuda.get_device_name(), layer=1, dtype='float16')
    def batch(block):
        lengths = [len(seq) for seq,_ in block]
        ids = torch.full((len(block),max(lengths)),tok.eos_token_id,dtype=torch.long,device='cuda')
        mask = torch.zeros_like(ids)
        for i,(seq,_) in enumerate(block):
            ids[i,:len(seq)] = torch.tensor(seq, device='cuda')
            mask[i,:len(seq)] = 1
        return ids, mask

    def forward(block, hook=None):
        ids, mask = batch(block)
        handle = layer.register_forward_hook(hook) if hook else None
        try:
            with torch.inference_mode():
                last = net.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
                hidden = last[torch.arange(len(block),device='cuda'),mask.sum(1)-1]
                return net.lm_head(hidden).float().cpu().numpy()
        finally:
            if handle is not None:
                handle.remove()

    def capture(rows, length):
        result = []
        for i in range(0,len(rows),8):
            block = rows[i:i+8]
            def grab(_, args, out):
                x = args[0].detach().float().cpu().numpy()
                result.extend(x[k,j:j+length].copy() for k,(_,j) in enumerate(block))
            forward(block,grab)
        return np.stack(result)

    train, test = paired_rows(tok,0), paired_rows(tok,64)
    if {tuple(t) for t,_ in train} & {tuple(t) for t,_ in test}:
        raise ValueError('Overlapping inputs')
    raw = capture(train,8)
    edit = TemporalChord.fit(raw[:128].reshape(64,2,8,-1),raw[128:],w)
    print('Calibration complete',flush=True)
    # Evaluate the entire prefix. The intervention never sees the known cue index.
    def probe(rows):
        records = []
        for i in range(0,len(rows),8):
            block = rows[i:i+8]
            def record(_, args, out):
                x = args[0].detach().float().cpu().numpy()
                y = out.detach().float().cpu().numpy().astype(float)
                delta = edit.correction(x)
                stock = x.astype(float) @ edit.first.weight.T
                if np.any(np.linalg.norm(delta,axis=-1)>.005*np.linalg.norm(stock,axis=-1)+1e-9):
                    raise ArithmeticError('Budget exceeded')
                earlier = edit.first.correction(x)
                for k,(_,j) in enumerate(block):
                    span = slice(j+1,j+12)
                    records.append(np.stack([z[k,span] for z in
                        (y, (y-delta).astype(np.float16).astype(float),
                         (y-earlier).astype(np.float16).astype(float))]))
            forward(block,record)
        return np.stack(records)
    obs = probe(test)
    report['projection'] = [dict(lag=i+1,**{name:metrics(obs[:,0,i],obs[:,k,i],64)
                           for k,name in [(1,'temporal'),(2,'product')]}) for i in range(11)]
    print('Projection checks complete',flush=True)
    eval_rows = questions(tok)
    predictions = {name:[] for name in ('stock','product','temporal')}
    for i in range(0,len(eval_rows),8):
        block = eval_rows[i:i+8]
        base = forward(block)
        predictions['stock'].extend(base.argmax(1).tolist())
        for label, fn in [('product',edit.first.correction),('temporal',edit.correction)]:
            def apply(_, args, out):
                delta = fn(args[0].detach().float().cpu().numpy())
                return (out.float()-torch.as_tensor(delta,device=out.device,dtype=torch.float32)).to(out.dtype)
            predictions[label].extend(forward(block,apply).argmax(1).tolist())
        if not np.array_equal(base.argmax(1),forward(block).argmax(1)):
            raise RuntimeError('Stock replay failed')
    answers = np.array([ans for _,ans in eval_rows])
    old = np.array(predictions['stock'])
    good = old==answers
    report['arithmetic'] = {}
    for name,values in predictions.items():
        new = np.array(values)
        now = new==answers
        report['arithmetic'][name] = dict(n=len(now),correct=int(now.sum()),lost=int((good & ~now).sum()),
                                          gained=int((~good & now).sum()),changed=int((old!=new).sum()))
    return report


if __name__=='__main__':
    start = time.monotonic()
    result = run()
    result['seconds'] = time.monotonic()-start
    path = Path(sys.argv[1]) if len(sys.argv)>1 else Path('qwen-results.json')
    with path.open('x') as f:
        json.dump(result,f,allow_nan=False,indent=2)
    print(json.dumps(result,allow_nan=False),flush=True)
