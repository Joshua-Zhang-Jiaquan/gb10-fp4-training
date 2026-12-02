"""Deterministic CPU mechanism tests. The block quantizer here emulates E2M1 weights only."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

LEVELS = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])
ARMS = ("all", "random", "hard", "precision")


def probabilities(logits):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    values = np.exp(shifted)
    return values / values.sum(axis=-1, keepdims=True)


def kl(p, q):
    return (p * (np.log(p) - np.log(q))).sum(axis=-1)


def quantize_weights(w):
    groups = w.reshape(len(w), -1, 16)
    scale = np.abs(groups).max(axis=2, keepdims=True) / 6
    magnitude = np.abs(groups) / np.where(scale == 0, 1, scale)
    distance = np.abs(magnitude[..., None] - LEVELS)
    # Prefer an even code at an exact midpoint.
    even = distance[..., ::2].argmin(-1) * 2
    odd = distance[..., 1::2].argmin(-1) * 2 + 1
    select_even = np.take_along_axis(distance, even[..., None], -1) <= np.take_along_axis(distance, odd[..., None], -1)
    codes = np.where(select_even[..., 0], even, odd)
    return (np.sign(groups) * LEVELS[codes] * scale).reshape(w.shape)


def mask(scores, eligible, fraction, rng=None):
    if not 0 < fraction <= 1 or scores.shape != eligible.shape:
        raise ValueError("invalid mask configuration")
    idx = np.flatnonzero(eligible)
    result = np.zeros(eligible.size, dtype=bool)
    if len(idx):
        k = math.ceil(fraction * len(idx))
        priority = scores.ravel()[idx] if rng is None else rng.random(len(idx))
        result[idx[np.argsort(-priority, kind="stable")[:k]]] = True
    return result.reshape(eligible.shape)


class Adapter:
    def __init__(self, base, seed):
        self.base = base
        self.a = np.random.default_rng(seed).normal(0, .06, (len(base), 8))
        self.b = np.zeros((8, base.shape[1]))

    def predict(self, features):
        return probabilities(features @ self.base + (features @ self.a) @ self.b)

    def step(self, items, rate):
        da = np.zeros_like(self.a)
        db = np.zeros_like(self.b)
        for features, target, selected, weight in items:
            if not np.any(selected):
                continue
            x = features[selected]
            delta = weight * (self.predict(x) - target[selected]) / len(x)
            da += x.T @ (delta @ self.b.T)
            db += (x @ self.a).T @ delta
        self.a -= rate * da
        self.b -= rate * db


def rollout(prefixes, embeddings, weight, rng, length=12):
    pair = prefixes.copy()
    features, targets = [], []
    for _ in range(length):
        x = (embeddings[pair[:, 0]] + embeddings[pair[:, 1]] * 2) / np.sqrt(5)
        p = probabilities(x @ weight)
        token = (rng.random((len(x), 1)) > p.cumsum(1)).sum(1).clip(max=p.shape[1]-1)
        features.append(x)
        targets.append(token)
        pair = np.stack([pair[:, 1], token], axis=1)
    return np.stack(features, axis=1), np.stack(targets, axis=1)


def matched_masks(hard, precision, seed, features=None):
    # Within each difficulty decile, both arms receive the identical quota.
    rank = np.argsort(hard.ravel(), kind="stable")
    groups = np.array_split(rank, 10)
    budget = math.ceil(.1 * rank.size)
    rng = np.random.default_rng(seed + 89)
    picks = {name: np.zeros(rank.size, dtype=bool) for name in ("matched_random", "matched_precision")}
    if features is not None:
        vectors=features.reshape(hard.size,-1)
        vectors=vectors/np.maximum(np.linalg.norm(vectors,axis=1,keepdims=True),1e-12)
        for name in ("trimmed","trimmed_diverse"):
            picks[name]=np.zeros(rank.size,dtype=bool)
    for i, group in enumerate(groups):
        count = budget // 10 + int(i < budget % 10)
        picks["matched_random"][rng.choice(group, count, replace=False)] = True
        order = np.argsort(-precision.ravel()[group], kind="stable")
        picks["matched_precision"][group[order[:count]]] = True
        if features is not None:
            ranked=group[order]
            keep=ranked[precision.ravel()[ranked]<=np.quantile(precision.ravel()[group],.99)]
            picks["trimmed"][keep[:count]]=True
            pool=keep[:4*count]
            chosen=[0]
            distance=1-vectors[pool] @ vectors[pool[0]]
            for _ in range(1,count):
                distance[chosen]=-np.inf
                next_pos=int(distance.argmax())
                chosen.append(next_pos)
                distance=np.minimum(distance,1-vectors[pool] @ vectors[pool[next_pos]])
            picks["trimmed_diverse"][pool[chosen]]=True
    return {name: value.reshape(hard.shape) for name, value in picks.items()}


def experiment(seed, matched=False, coverage=False, diverse=False):
    rng = np.random.default_rng(seed)
    dim, vocab = 32, 48
    embeddings = rng.normal(size=(vocab, dim))
    teacher = rng.normal(0, .3, (dim, vocab))
    base = quantize_weights(teacher)
    pairs = np.array([(i,j) for i in range(vocab) for j in range(vocab)])
    rng.shuffle(pairs)
    x, y = rollout(pairs[:512], embeddings, base, rng)
    xt, _ = rollout(pairs[512:768], embeddings, teacher, rng)
    xt = xt.reshape(-1,dim)
    pt = probabilities(xt @ teacher)
    p, q = probabilities(x @ teacher), probabilities(x @ base)
    scores = kl(p,q)
    hard = -np.log(np.take_along_axis(q, y[...,None], -1)[...,0])
    perms = [rng.permutation(len(x)) for _ in range(6)]
    rows = []
    controls = matched_masks(hard, scores, seed, x if diverse else None) if matched else {}
    if coverage:
        _, reps, train_index, counts = np.unique(x.reshape(-1,dim),axis=0,return_index=True,return_inverse=True,return_counts=True)
        train_index=train_index.ravel()
        keys={tuple(z) for z in x.reshape(-1,dim)}
        seen=np.array([tuple(z) in keys for z in xt])
        assert seen.any() and (~seen).any()
        count=math.ceil(.1*y.size)
        controls = {arm: None for arm in ARMS}
        for name,priority in (("unique_random",np.random.default_rng(seed+91).random(y.shape)),
                              ("unique_precision",scores),("unique_hard",hard)):
            chosen = reps[np.argsort(-priority.ravel()[reps],kind="stable")[:count]]
            chosen_mask=np.zeros(y.size,dtype=bool)
            chosen_mask[chosen]=True
            controls[name]=chosen_mask.reshape(y.shape)
    for arm in (controls if (matched or coverage) else ARMS):
        model = Adapter(base, seed + 17)
        selected = mask(hard if arm == "hard" else scores, np.ones_like(y,dtype=bool),
                        1 if arm == "all" else .1,
                        np.random.default_rng(seed + 37) if arm == "random" else None)
        if controls.get(arm) is not None:
            selected = controls[arm]
        start = float(kl(pt, model.predict(xt)).mean())
        for order in perms:
            for ids in np.array_split(order,32):
                model.step([(x[ids],p[ids],selected[ids],1.)], .8)
        rows.append(dict(seed=seed,arm=arm,contexts=512,eligible=y.size,
                         selected=int(selected.sum()),updates=len(perms)*32,
                         initial_kl=start,final_kl=float(kl(pt,model.predict(xt)).mean())))
        if coverage:
            test_kl=kl(pt,model.predict(xt))
            rows[-1].update(distinct_selected=int(np.unique(train_index[selected.ravel()]).size),
                eligible_distinct=len(counts),seen_positions=int(seen.sum()),
                unseen_positions=int((~seen).sum()), seen_kl=float(test_kl[seen].mean()),
                unseen_kl=float(test_kl[~seen].mean()))
    return rows


def continual(seed, policy):
    # Controlled keyed records. Test vectors are independently perturbed versions.
    rng = np.random.default_rng(seed)
    n, dim, vocab = 32, 32, 16
    keys = rng.normal(size=(n,dim))
    train = keys[:,None,:] + rng.normal(0,.12,(n,6,dim))
    test = keys[:,None,:] + rng.normal(0,.12,(n,4,dim))
    model = Adapter(quantize_weights(rng.normal(0,.08,(dim,vocab))),seed)
    labels, previous_records, rows = {}, [], []
    for episode in range(5):
        new = list(range(episode*6,episode*6+6))
        revised = [] if episode == 0 else [(episode-1)*6]
        changed = new + revised
        # Purge superseded versions before recording prior targets.
        old = [i for i in previous_records if i not in changed]
        for i in changed:
            old_label = labels.get(i,-1)
            labels[i] = (old_label + 1 + seed % (vocab-1)) % vocab
            if i in new:
                labels[i] = (i*7 + seed) % vocab
        x = train[changed].reshape(-1,dim)
        yt = np.repeat([labels[i] for i in changed],6)
        target = np.eye(vocab)[yt]
        # At most 24 replay records, using one exemplar per key.
        old = old[-24:]
        xr = train[old,0]
        prior = model.predict(xr) if old else np.empty((0,vocab))
        pre = {i:float((model.predict(test[i]).argmax(-1)==labels[i]).mean())
               for i in labels}
        for step in range(40):
            prob = model.predict(x)
            hard = -np.log(prob[np.arange(len(yt)),yt])
            select = mask(hard,np.ones(len(yt),bool),1 if policy=="all" else .1,
                          rng if policy=="random" else None)
            items = [(x,target,select,1.)]
            if old and policy!="no_replay":
                drift = kl(prior,model.predict(xr))
                rm = mask(drift,np.ones(len(xr),bool),1 if policy=="all" else .1,
                          rng if policy in ("random","random_replay") else None)
                items.append((xr,prior,rm,.5))
            model.step(items,.15)
        scores = {i:float((model.predict(test[i]).argmax(-1)==labels[i]).mean())
                  for i in labels}
        def mean(ids, values):
            return float(np.mean([values[i] for i in ids])) if ids else None
        previous_records = [i for i in previous_records if i not in changed] + changed
        rows.append(dict(seed=seed,policy=policy,episode=episode+1,new=mean(new,scores),
                         new_before=mean(new,pre),replacement=mean(revised,scores),
                         unchanged=mean([i for i in labels if i not in changed],scores),
                         records={str(i):v for i,v in scores.items()},
                         known=len(labels),replay_records=len(old)))
    return rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    args=ap.parse_args()
    rows, episodes=[],[]
    for seed in (11,23,37):
        rows.extend(experiment(seed))
        for policy in ("all","random","no_replay","random_replay","drift"):
            episodes.extend(continual(seed,policy))
    payload=dict(scope="synthetic CPU reference; FP64 math and weight-only E2M1 emulation",
                 seeds=[11,23,37],recovery=rows,continual=episodes)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n")
    print(hashlib.sha256(args.out.read_bytes()).hexdigest(),args.out)


if __name__=="__main__":
    main()
