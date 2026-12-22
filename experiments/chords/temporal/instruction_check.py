"""CPU or CUDA check on pinned Qwen2.5-1.5B-Instruct. No private data or API calls for inference."""
import hashlib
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


WEIGHT_HASH = 'dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee'


def recall_questions(tok):
    """Retain the period and the following ' and' from new target rows."""
    rows = paired_rows(tok,128)[:128:2]
    result = []
    for i,(ids,j) in enumerate(rows):
        digit = str((7*i+3)%10)
        suffix = tok.encode(f' recorded the code {digit}.\nThe code was ', add_special_tokens=False)
        target = tok.encode(digit, add_special_tokens=False)
        if len(target)!=1:
            raise ValueError('Expected a single digit token')
        result.append((ids[:j+2]+suffix,target[0]))
    return result


def run(local=None, *, recall=False):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    dtype = torch.float16 if device=='cuda' else torch.bfloat16
    if local:
        with (Path(local)/'model.safetensors').open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=WEIGHT_HASH:
                raise ValueError('Unexpected checkpoint')
    options = dict(revision=REV, trust_remote_code=False, local_files_only=bool(local))
    tok = AutoTokenizer.from_pretrained(local or MODEL, **options)
    net = AutoModelForCausalLM.from_pretrained(local or MODEL, **options,
        dtype=dtype, use_safetensors=True).to(device).eval()
    print('Model loaded', device, dtype, flush=True)
    layer = net.model.layers[1].mlp.down_proj
    if layer.bias is not None:
        raise ValueError('Expected a bias-free projection')
    w = layer.weight.detach().float().cpu().numpy()
    report = dict(model=MODEL, revision=REV, python=platform.python_version(),
                  transformers=transformers.__version__, torch=str(torch.__version__),
                  device=torch.cuda.get_device_name() if device=='cuda' else 'cpu',
                  layer=1, dtype=str(dtype), local_weight_hash=WEIGHT_HASH if local else None)
    def batch(block):
        lengths = [len(seq) for seq,_ in block]
        ids = torch.full((len(block),max(lengths)),tok.eos_token_id,dtype=torch.long,device=device)
        mask = torch.zeros_like(ids)
        for i,(seq,_) in enumerate(block):
            ids[i,:len(seq)] = torch.tensor(seq, device=device)
            mask[i,:len(seq)] = 1
        return ids, mask

    class Captured(Exception):
        pass

    def subtract(out, delta):
        return (out.float()-torch.as_tensor(delta,device=out.device,dtype=torch.float32)).to(out.dtype)

    def forward(block, hook=None, *, capture_only=False):
        def intercept(module, args, out):
            result = hook(module, args, out)
            if capture_only:
                raise Captured
            return result
        ids, mask = batch(block)
        handle = layer.register_forward_hook(intercept) if hook else None
        try:
            with torch.inference_mode():
                last = net.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
                hidden = last[torch.arange(len(block),device=device),mask.sum(1)-1]
                logits = net.lm_head(hidden).float().cpu().numpy()
                if not np.isfinite(logits).all():
                    raise ArithmeticError('Nonfinite logits')
                return logits
        except Captured:
            return None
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
            forward(block,grab,capture_only=True)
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
                changed = [subtract(out, d).float().cpu().numpy().astype(float) for d in (delta,earlier)]
                for k,(_,j) in enumerate(block):
                    span = slice(j+1,j+12)
                    records.append(np.stack([z[k,span] for z in
                        (y, *changed)]))
            forward(block,record,capture_only=True)
        return np.stack(records)
    if recall:
        eval_rows = recall_questions(tok)
    else:
        obs = probe(test)
        report['projection'] = [dict(lag=i+1,**{name:metrics(obs[:,0,i],obs[:,k,i],64)
                               for k,name in [(1,'temporal'),(2,'product')]}) for i in range(11)]
        print('Projection checks complete',flush=True)
        eval_rows = questions(tok)
    predictions = {name:[] for name in ('stock','product','temporal')}
    touched = {label:[] for label in ('product','temporal')}
    shifted = {label:[] for label in touched}
    for i in range(0,len(eval_rows),8):
        block = eval_rows[i:i+8]
        base = forward(block)
        predictions['stock'].extend(base.argmax(1).tolist())
        for label, fn in [('product',edit.first.correction),('temporal',edit.correction)]:
            def apply(_, args, out):
                delta = fn(args[0].detach().float().cpu().numpy())
                changed = subtract(out,delta)
                for k,(seq,_) in enumerate(block):
                    touched[label].append(int((changed[k,:len(seq)]!=out[k,:len(seq)]).any(-1).sum()))
                return changed
            logits = forward(block,apply)
            predictions[label].extend(logits.argmax(1).tolist())
            shifted[label].extend(np.max(np.abs(logits-base),axis=1).tolist())
        if not np.array_equal(base,forward(block)):
            raise RuntimeError('Stock replay failed')
        print('Answers and stock replay', i+len(block), flush=True)
    report['traces'] = dict(predictions=predictions, expected=[a for _,a in eval_rows],
                            changed_rows=touched, max_logit_difference=shifted)
    answers = np.array([ans for _,ans in eval_rows])
    old = np.array(predictions['stock'])
    good = old==answers
    task = 'recall' if recall else 'arithmetic'
    report[task] = {}
    for name,values in predictions.items():
        new = np.array(values)
        now = new==answers
        report[task][name] = dict(n=len(now),correct=int(now.sum()),lost=int((good & ~now).sum()),
                                          gained=int((~good & now).sum()),changed=int((old!=new).sum()))
    return report


if __name__=='__main__':
    start = time.monotonic()
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('output', nargs='?', type=Path, default=Path('qwen-results.json'))
    parser.add_argument('local', nargs='?', type=Path)
    parser.add_argument('--recall', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Choose a new output path')
    result = run(args.local, recall=args.recall)
    result['seconds'] = time.monotonic()-start
    with args.output.open('x') as f:
        json.dump(result,f,allow_nan=False,indent=2)
    print(json.dumps(result,allow_nan=False),flush=True)
