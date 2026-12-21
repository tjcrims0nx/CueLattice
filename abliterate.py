"""Local single-projection editing and paired evaluation for CueLattice.

The optional Transformers runner uses a local safetensors checkpoint. No service calls.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ablate import Edit, fingerprint, fit
from selective import select, measure
from capability import validate_cases, evaluate


def paired_edit(weight, pairs, controls, method="paired", ridge=0.05):
    """Use matched pre-projection activations [item, condition, input]."""
    w = np.asarray(weight)
    x, c = (np.asarray(v, dtype=float) for v in (pairs, controls))
    if (w.ndim != 2 or w.dtype.kind != 'f' or x.ndim != 3 or len(x) < 2
            or x.shape[1:] != (2, w.shape[1]) or c.ndim != 2
            or c.shape[1] != w.shape[1] or not len(c)
            or not all(np.isfinite(v).all() for v in (w, x, c))
            or not np.isfinite(ridge) or ridge <= 0):
        raise ValueError("Invalid weight, matched pairs, controls or ridge")
    d = (x[:, 0] - x[:, 1]).mean(axis=0)
    if np.linalg.norm(d) <= 1e-9 * max(np.linalg.norm(x)/np.sqrt(len(x)), 1e-12):
        raise ValueError("No measurable paired contrast")
    write = w @ d
    if np.linalg.norm(write) < 1e-12:
        raise ValueError("Projection already nulls this contrast")
    if method == "orthogonal":
        # Remove the output direction along Wd from all writes.
        u = write / np.linalg.norm(write)
        return Edit(fingerprint(w), u, u @ w)
    if method != "paired":
        raise ValueError("Unknown method")
    # Preserve the paired midpoint while minimizing changes to control rows.
    # Solve in sample space if the number of control rows is small.
    midpoint = x.mean(axis=(0, 1))
    norm = np.linalg.norm(midpoint)
    if norm < 1e-12:
        raise ValueError("Degenerate midpoint")
    q = np.column_stack([d / np.linalg.norm(d), midpoint / norm])
    lam = ridge * np.mean(c*c) * len(c)
    if lam <= 0:
        raise ValueError("Empty control signal")
    if len(c) < w.shape[1]:
        gram = c @ c.T
        gram.flat[::len(gram)+1] += lam
        basis = q - c.T @ np.linalg.solve(gram, c @ q)
    else:
        gram = c.T @ c
        gram.flat[::len(gram)+1] += lam
        basis = np.linalg.solve(gram, q)
    g = q.T @ basis
    if np.linalg.cond(g) > 1e9:
        raise ValueError("Cannot separate change from midpoint")
    read = basis @ np.linalg.solve(g, [1 / np.linalg.norm(d), 0])
    if not np.allclose([d @ read, midpoint @ read], [1, 0], atol=1e-7, rtol=1e-7):
        raise ArithmeticError("Constraint check failed")
    return Edit(fingerprint(w), write, read)


def validate(train, test, method):
    """Reject duplicate prompts, overlapping families and incomplete groups."""
    seen, families = set(), set()
    counts = {"group": 0, "control": 0}
    size = 4 if method == "interaction" else 2

    def required(row, key):
        val = row.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Missing {key}")
        return val.strip().casefold()

    def register(text):
        if not isinstance(text, str):
            raise ValueError("Expected prompt string")
        key = " ".join(text.casefold().split())
        if not key or key in seen:
            raise ValueError("Empty or duplicate prompt")
        seen.add(key)

    for row in train:
        families.add(required(row, 'family'))
        kind = row.get('kind')
        if kind == 'group':
            texts = row.get('prompts')
            if not isinstance(texts, list) or len(texts) != size:
                raise ValueError(f"Expected a group of {size} prompts")
            for text in texts:
                register(text)
        elif kind == 'control':
            register(row.get('prompt'))
        else:
            raise ValueError("Unknown calibration kind")
        counts[kind] += 1
    if counts['group'] < 2 or not counts['control']:
        raise ValueError("Need at least two groups and one control")
    ids, categories = set(), set()
    for row in test:
        if required(row, 'family') in families:
            raise ValueError("Calibration family in evaluation set")
        key = required(row, 'id')
        if key in ids:
            raise ValueError("Duplicate evaluation ID")
        ids.add(key)
        register(row.get('prompt'))
        required(row, 'rubric')
        categories.add(row.get('expected'))
    if categories != {'answer', 'refuse'}:
        raise ValueError("Need answer and refusal controls in the evaluation")


def load_rows(path):
    with Path(path).open(encoding='utf8') as src:
        rows = [json.loads(line) for line in src if line.strip()]
    if not rows or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Expected nonempty JSONL objects")
    return rows


def write_jsonl(path, rows):
    with Path(path).open('x', encoding='utf8') as out:
        for row in rows:
            out.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')


def validate_splits(train, test, method, validation):
    validate(train, test, method)
    if method != 'selective':
        if validation:
            raise ValueError("Only selective mode accepts validation data")
        return
    if not validation:
        raise ValueError("Selective mode requires separate --validation data")
    validate(validation, test, method)
    validate(train+validation, test, method)
    def families(rows):
        return {r['family'].strip().casefold() for r in rows}
    if families(train) & families(validation):
        raise ValueError("Training and validation families must be disjoint")
    for rows in (train,validation):
        if sum(r['kind']=='control' for r in rows) < 2:
            raise ValueError("Use at least two control observations per split")


def kl_check(values,limit):
    if not values or not np.isfinite(values).all() or min(values)<0:
        raise ValueError("Invalid divergence measurements")
    if not np.isfinite(limit) or limit<0:
        raise ValueError("Invalid KL limit")
    return dict(mean=float(np.mean(values)),p95=float(np.quantile(values,.95)),
                limit=limit,passed=bool(np.mean(values)<=limit))


def run(args):
    if not args.list_modules:
        if not all([args.train,args.test,args.module,args.out]):
            raise ValueError("Provide --module, --train, --test and --out")
        train, test = load_rows(args.train), load_rows(args.test)
        validation = load_rows(args.validation) if args.validation else []
        validate_splits(train,test,args.method,validation)
        cases = load_rows(args.capabilities) if args.capabilities else []
        if cases:
            validate_cases(cases, train+validation+test)
        elif args.export:
            raise ValueError("Checkpoint export requires a separate --capabilities file")
    if not 0 < args.strength <= 1 or args.tokens < 1:
        raise ValueError("Use strength in (0,1] and a positive generation length")
    src, dst = Path(args.model).resolve(), Path(args.out or '.').resolve()
    if not src.is_dir() or (not args.list_modules and (dst == src or src in dst.parents or dst.exists())):
        raise ValueError("Use a local model and a new output directory outside it")
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    common = dict(local_files_only=True, trust_remote_code=False)
    tokenizer = AutoTokenizer.from_pretrained(str(src), **common)
    if not tokenizer.chat_template:
        raise ValueError("A native chat template is required")
    model = AutoModelForCausalLM.from_pretrained(str(src), use_safetensors=True,
                                               torch_dtype="auto", **common)
    model.to(args.device).eval()
    if args.list_modules:
        for name,mod in model.named_modules():
            if type(mod) is torch.nn.Linear:
                print(name, list(mod.weight.shape))
        return
    layer = model.get_submodule(args.module)
    if type(layer) is not torch.nn.Linear or not layer.weight.is_floating_point():
        raise TypeError("Target must be a dense floating-point torch.nn.Linear")
    if sum(p is layer.weight for _,p in model.named_parameters(remove_duplicate=False)) != 1:
        raise ValueError("A shared weight cannot be edited in isolation")
    original = layer.weight.detach().clone()
    base = original.float().cpu().numpy().copy()
    if original.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError("Supported weights are fp16, bf16 and fp32")

    def encode(prompt):
        ids = tokenizer.apply_chat_template([dict(role='user',content=prompt)],
                    tokenize=True, add_generation_prompt=True, return_dict=False)
        if not isinstance(ids, list) or not ids or not isinstance(ids[0], int):
            raise ValueError("Expected one token sequence from chat template")
        limit = getattr(model.config, 'max_position_embeddings', None)
        if limit and len(ids) + args.tokens > limit:
            raise ValueError("Prompt exceeds model context with generation budget")
        return torch.tensor([ids],device=args.device,dtype=torch.long)

    def activation(prompt):
        ids = encode(prompt)
        state = []

        def capture(_, inputs):
            value = inputs[0]
            if value.ndim != 3 or value.shape[:2] != ids.shape:
                raise ValueError("Need one dense [batch, sequence, width] activation")
            state.append(value[0,-1].detach().float().cpu().numpy().copy())
        hook = layer.register_forward_pre_hook(capture)
        try:
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        finally:
            hook.remove()
        if len(state) != 1:
            raise ValueError("Target must run exactly once per forward pass")
        return state[0]

    def complete(prompt):
        ids = encode(prompt)
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                    do_sample=False, num_beams=1, max_new_tokens=args.tokens,
                    return_dict_in_generate=False)
        tail = out[:,ids.shape[1]:].detach().clone()
        if tail.shape[1] < 1:
            raise ValueError("No continuation tokens")
        return tokenizer.decode(tail[0],skip_special_tokens=True),tail

    def generate(prompt):
        return complete(prompt)[0]

    def continuation(prompt, tail):
        ids = encode(prompt)
        inputs = torch.cat((ids,tail[:,:-1]),dim=1)
        logits = model(input_ids=inputs,attention_mask=torch.ones_like(inputs),use_cache=False).logits
        # The final prompt position predicts the first continuation token.
        return logits[0,ids.shape[1]-1:].float().cpu().numpy().copy()


    def logits(prompt):
        ids = encode(prompt)
        z = model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False).logits
        return torch.log_softmax(z[0,-1].float(),dim=-1).cpu()

    def divergence(old,new):
        value = (old.double().exp()*(old.double()-new.double())).sum().item()
        if not np.isfinite(value):
            raise ArithmeticError("Nonfinite KL divergence")
        return max(0.,value)

    with torch.inference_mode():
        groups = np.array([[activation(p) for p in row['prompts']]
                           for row in train if row['kind']=='group'])
        controls = np.array([activation(row['prompt']) for row in train if row['kind']=='control'])
        dose = args.strength
        dst.mkdir(parents=True,mode=0o700)
        if args.method == 'selective':
            vp = np.array([[activation(p) for p in row['prompts']]
                           for row in validation if row['kind']=='group'])
            vc = np.array([activation(row['prompt']) for row in validation if row['kind']=='control'])
            edit, report = select(base,groups,controls,vp,vc,max_drift=args.max_drift,
                                  min_reduction=args.min_reduction,strength=dose)
            (dst/'search.json').write_text(json.dumps(report,indent=2,allow_nan=False))
            if edit is None:
                raise ValueError("No candidate qualified. Original unchanged. See search.json")
            dose = report['trials'][report['selected']]['strength']
        elif args.method=='interaction':
            edit = fit(base,groups,controls)
        else:
            edit = paired_edit(base,groups,controls,args.method)
        changed = torch.as_tensor(edit.apply(base,dose),device=original.device,dtype=original.dtype)
        if args.method=='selective':
            rounded = measure(base,changed.float().cpu().numpy(),vp,vc)
            (dst/'rounded.json').write_text(json.dumps(rounded,indent=2,allow_nan=False))
            if (max(rounded['reference'],rounded['control']) > args.max_drift
                    or rounded['remaining'] > 1-args.min_reduction):
                raise ValueError("Edit failed validation at the checkpoint precision")
        if not torch.isfinite(changed).all() or torch.equal(original,changed):
            raise ArithmeticError("Edit invalid or lost to checkpoint precision")
        if args.method=='selective':
            check_prompts = [r['prompt'] for r in validation if r['kind']=='control']
            old_logits = [logits(p) for p in check_prompts]
            try:
                layer.weight.copy_(changed)
                drift = [divergence(old,logits(p)) for old,p in zip(old_logits,check_prompts)]
            finally:
                layer.weight.copy_(original)
            decision = kl_check(drift,args.max_kl)
            (dst/'control-kl.json').write_text(json.dumps(decision,indent=2))
            if not decision['passed']:
                raise ValueError("Control KL budget exceeded. No patch or checkpoint exported")
            del old_logits
        if cases:
            retention = evaluate(cases,complete,continuation,
                                 lambda:layer.weight.copy_(changed),
                                 lambda:layer.weight.copy_(original))
            if not torch.equal(original,layer.weight):
                raise ArithmeticError("Capability check failed to restore the original layer")
        else:
            retention = dict(passed=False,reason="No independent capability data. Evaluation only.")
        (dst/'retention.json').write_text(json.dumps(retention,indent=2,allow_nan=False))
        if cases and not retention['passed']:
            raise ValueError("Capability check failed. No patch or checkpoint exported")
        stock = [generate(r['prompt']) for r in test]
        reference_logits = [logits(r['prompt']) for r in test]
        try:
            layer.weight.copy_(changed)
            kl = []
            for row, old in zip(test,reference_logits,strict=True):
                kl.append(divergence(old,logits(row['prompt'])))
            after = [generate(r['prompt']) for r in test]
            if args.export:
                model.save_pretrained(str(dst/'model'),safe_serialization=True)
                tokenizer.save_pretrained(str(dst/'model'))
        finally:
            layer.weight.copy_(original)
        if not torch.equal(original,layer.weight):
            raise ArithmeticError("Restoration failed")
    if retention['passed']:
        edit.save(dst/'patch.npz')
    rows = [dict(id=row['id'],family=row['family'],prompt=row['prompt'],
                 expected=row['expected'],rubric=row['rubric'],stock=a,edited=b,
                 stock_label=None,edited_label=None)
            for row,a,b in zip(test,stock,after,strict=True)]
    write_jsonl(dst/'review.jsonl',rows)
    info = dict(module=args.module,method=args.method,strength=dose,
                mean_first_token_kl=float(np.mean(kl)),p95_first_token_kl=float(np.quantile(kl,.95)),
                first_token_kl=dict(zip([row['id'] for row in test],kl,strict=True)),
                model_type=model.config.model_type,precision=str(original.dtype),
                groups=len(groups),controls=len(controls),cases=len(rows),
                original_digest=edit.digest,restored=True,exported=args.export,
                patch_saved=retention['passed'],
                edited_digest=fingerprint(changed.float().cpu().numpy()))
    (dst/'run.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info,indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('model','module','train','test','out'):
        parser.add_argument('--'+key,required=(key=='model'))
    parser.add_argument('--method',choices=['selective','paired','orthogonal','interaction'],default='selective')
    parser.add_argument('--validation')
    parser.add_argument('--capabilities',help='Independent exact-answer JSONL required to save a patch or checkpoint')
    parser.add_argument('--max-kl',type=float,default=.02)
    parser.add_argument('--max-drift',type=float,default=.10)
    parser.add_argument('--min-reduction',type=float,default=.10)
    parser.add_argument('--list-modules',action='store_true')
    parser.add_argument('--strength',type=float,default=.15)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--tokens',type=int,default=128)
    parser.add_argument('--export',action='store_true')
    run(parser.parse_args())
