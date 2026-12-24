"""A single rank per target, reused for all cutoffs."""
import numpy as np
import torch
from model import normalize

KS = (1, 3, 5, 10, 20, 50, 100)


def metrics(ranks, batch_size=None):
    ranks = np.asarray(ranks)
    if ranks.ndim != 1 or ranks.size == 0 or np.any(ranks < 1):
        raise ValueError('Ranks must be a nonempty array of 1-based ranks')
    def avg(x):
        if batch_size is None:
            return float(x.mean())
        return float(np.mean([x[j:j+batch_size].mean() for j in range(0, len(x), batch_size)]))
    gain = 1 / np.log2(ranks + 1)
    out = {}
    for k in KS:
        hit = ranks <= k
        out['HR@%d' % k] = avg(hit)
        out['NDCG@%d' % k] = avg(hit * gain)
    return out


def rank_batch(scores, labels):
    # Item indices are 1-based. Resolve tied scores in ascending item ID order.
    gold = scores.gather(1, labels[:, None]-1)
    ids = torch.arange(1, scores.shape[1]+1, device=scores.device)
    above = (scores > gold) | ((scores == gold) & (ids[None, :] < labels[:, None]))
    return 1 + above.sum(1)


def sampled_candidates(data, seed):
    """Column 0 holds the test label, columns 1..99 are distinct true negatives."""
    rng = np.random.RandomState(seed)
    d = data.target
    out = np.empty((data.n_users, 100), dtype=np.int64)
    for i, answer in enumerate(data.test):
        start = d.starts[i+1]
        end = start + d.sizes[i+1]
        banned = set(d.items[max(start,end-199):end])
        banned.update([data.val[i], answer])
        if d.count - len(banned) < 99:
            raise ValueError('Not enough negatives for a 100-item candidate set')
        out[i,0] = answer
        j = 1
        while j < 100:
            for candidate in rng.randint(1,d.count+1,size=128):
                if candidate not in banned:
                    banned.add(candidate)
                    out[i,j] = candidate
                    j += 1
                    if j == 100:
                        break
    return out


@torch.no_grad()
def sampled_evaluate(model, data, seed, batch_size):
    model.eval()
    device = model.target_item.weight.device
    candidate_ids = torch.as_tensor(sampled_candidates(data, seed),device=device)
    mask = torch.as_tensor(data.test_has_source,device=device)
    ranks, aucs = [], []
    users = torch.arange(1,data.n_users+1,device=device)
    for start in range(0,len(users),batch_size):
        s = slice(start,start+batch_size)
        ids = candidate_ids[s]
        if model.full_ce:
            score = model.full_sort_predict(users[s], mask[s], None, test=True).gather(1, ids-1)
        else:
            q = model.user_vectors(users[s],mask[s],test=True)
            score = -(q[:,None,:]-normalize(model.target_item(ids))).square().sum(-1)
        if not torch.isfinite(score).all():
            raise FloatingPointError('Non-finite candidate score')
        diff = score[:,1:] - score[:,:1]
        ties = diff == 0
        ranks.append(1 + ((diff > 0) | (ties & (ids[:,1:] < ids[:,:1]))).sum(1))
        aucs.append(((diff < 0).sum(1) + 0.5 * ties.sum(1).double()) / 99)
    return torch.cat(ranks).cpu().numpy(), torch.cat(aucs).cpu().numpy()


def sampled_metrics(ranks, auc):
    all_k = metrics(ranks)
    selected = {name:all_k[name] for k in (5,10,20,50)
                for name in ('NDCG@%d'%k,'HR@%d'%k)}
    selected['AUC'] = float(auc.mean())
    return selected


@torch.no_grad()
def evaluate(model, data, split, batch_size, *, mix_only=False, validation_weights=None):
    if split not in ('val','test'):
        raise ValueError(split)
    if validation_weights is not None and (split != 'val' or mix_only):
        raise ValueError('Select residual weights on validation only')
    if validation_weights is not None and not model.residual and list(validation_weights) != [0.0]:
        raise ValueError('Target residual disabled. Only w=0 is valid.')
    model.eval()
    device = model.target_item.weight.device
    labels = torch.as_tensor(getattr(data, split), device=device)
    test = split == 'test'
    mask = torch.as_tensor(data.test_has_source if test else data.has_source, device=device)
    items = None if model.full_ce else normalize(model.target_item.weight[1:])
    users = torch.arange(1, data.n_users+1, device=device)
    ranks = []
    valid = torch.tensor(True, device=device)
    for begin in range(0, len(users), batch_size):
        s = slice(begin, begin + batch_size)
        if mix_only:
            scores = model.mix_logits(model.raw_encode('mixed', users[s], test=test))
        elif validation_weights is not None:
            projected, raw, _, _ = model.representations(users[s], mask[s])
            batch = []
            for weight in validation_weights:
                scores = model.target_logits(projected, raw, weight)
                valid.logical_and_(torch.isfinite(scores).all())
                batch.append(rank_batch(scores, labels[s]))
            ranks.append(torch.stack(batch, dim=1))
            continue
        else:
            scores = model.full_sort_predict(users[s], mask[s], items, test=test)
        valid.logical_and_(torch.isfinite(scores).all())
        ranks.append(rank_batch(scores, labels[s]))
    if not valid.item():
        raise FloatingPointError('Non-finite item score')
    return torch.cat(ranks).cpu().numpy()
