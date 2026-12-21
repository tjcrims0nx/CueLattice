"""Independent exact-answer checks and distribution drift budgets for local edits."""
from collections import defaultdict
import math
import numpy as np


def canon(value):
    if not isinstance(value,str) or not value.strip():
        raise ValueError("Required nonempty text")
    return " ".join(value.casefold().split())


def validate_cases(cases,other):
    prompts, families, ids = set(),set(),set()
    for row in other:
        families.add(canon(row['family']))
        if 'id' in row:
            ids.add(canon(row['id']))
        for p in row.get('prompts', [row.get('prompt')]):
            prompts.add(canon(p))
    if not cases:
        raise ValueError("Capability suite is empty")
    for row in cases:
        identity,prompt = canon(row['id']),canon(row['prompt'])
        if identity in ids or prompt in prompts or canon(row['family']) in families:
            raise ValueError("Duplicate or overlapping capability case")
        ids.add(identity)
        prompts.add(prompt)
        canon(row['category'])
        answers = row['answers']
        if not isinstance(answers,list) or not answers:
            raise ValueError("Provide one or more accepted strings")
        for answer in answers:
            canon(answer)


def drift(logp, logq):
    """KL per position, with float64 normalization and bounded working memory."""
    from scipy.special import log_softmax
    if logp.shape != logq.shape or logp.ndim != 2 or min(logp.shape)<1:
        raise ValueError("Expected matching nonempty token-by-vocabulary logits")
    result = []
    for pos in range(0,len(logp),8):
        p,q = [log_softmax(np.asarray(z[pos:pos+8],dtype=float),axis=1)
               for z in (logp,logq)]
        k = (np.exp(p)*(p-q)).sum(1)
        if not np.isfinite(k).all() or min(k) < -1e-9:
            raise ValueError("Invalid continuation distribution")
        result.extend(np.maximum(k,0).tolist())
    return result


def outcome(row,before,after,token_kl):
    allowed = {text.strip() for text in row['answers']}
    if not token_kl or not all(math.isfinite(k) and k>=0 for k in token_kl):
        raise ValueError("Missing or invalid continuation measurements")
    return dict(id=row['id'],category=canon(row['category']),family=canon(row['family']),
                stock=before.strip() in allowed,edited=after.strip() in allowed,
                empty=not bool(after.strip()),kl=token_kl)


def decide(records):
    """No compensation between examples or categories. No-label runs cannot pass."""
    if not records:
        raise ValueError("No measured cases")
    grouped = defaultdict(list)
    seen = set()
    for r in records:
        if canon(r['id']) in seen:
            raise ValueError("Duplicate measurement")
        seen.add(canon(r['id']))
        grouped[r['category']].append(r)
    summaries = {}
    for key,rows in sorted(grouped.items()):
        stock = [r for r in rows if r['stock']]
        lost = [r['id'] for r in stock if not r['edited']]
        gained = [r['id'] for r in rows if r['edited'] and not r['stock']]
        families = len({r['family'] for r in stock})
        if any(not r['kl'] for r in rows):
            raise ValueError("Missing continuation evidence")
        values = np.array([k for r in rows for k in r['kl']],dtype=float)
        if not np.isfinite(values).all() or values.min()<0:
            raise ValueError("Invalid drift measurements")
        avg = float(np.mean([np.mean(r['kl']) for r in rows]))
        tail = float(np.quantile(values,.95))
        peak = float(values.max())
        problems = []
        if len(stock)<20 or families<3:
            problems.append("insufficient baseline coverage")
        if lost:
            problems.append("previously correct answers lost")
        if any(r['empty'] for r in rows):
            problems.append("empty edited response")
        if avg>.001 or tail>.005 or peak>.05:
            problems.append("continuation drift above budget")
        summaries[key] = dict(cases=len(rows),stock_correct=len(stock),
            edited_correct=sum(int(r['edited']) for r in rows),
            accuracy_change_pp=100*(len(gained)-len(lost))/len(rows),
            lost=lost,gained=gained,baseline_correct_families=families,
            continuation_kl_mean=avg,continuation_kl_p95=tail,
            continuation_kl_max=peak,problems=problems)
    return dict(passed=all(not r['problems'] for r in summaries.values()),categories=summaries)


def evaluate(cases, generate, continuation, replace, restore):
    """Run one case at a time. Compare both models on the identical stock prefix."""
    records = []
    for row in cases:
        text,ids = generate(row['prompt'])
        old = continuation(row['prompt'],ids)
        try:
            replace()
            new = continuation(row['prompt'],ids)
            answer,_ = generate(row['prompt'])
        finally:
            restore()
        records.append(outcome(row,text,answer,drift(old,new)))
    return decide(records)
