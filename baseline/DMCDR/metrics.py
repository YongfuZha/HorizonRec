"""A single rank per target, reused for all cutoffs."""
import numpy as np
import torch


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


@torch.no_grad()
def evaluate(model, data, split, batch_size, seed):
    if split not in ('val', 'test'):
        raise ValueError(split)
    model.eval()
    device = model.target_item.weight.device
    # Reuse validation noise across epochs without advancing the training RNG.
    rng = torch.Generator(device=device).manual_seed(seed + (1 if split == 'val' else 2))
    labels = torch.as_tensor(getattr(data, split), device=device)
    ranks = []
    for start in range(0, data.n_users, batch_size):
        y = labels[start:start+batch_size]
        users = torch.arange(start+1, start+len(y)+1, device=device)
        scores = model.predict(users, rng, test=split == 'test')
        if not torch.isfinite(scores).all():
            raise FloatingPointError('Non-finite prediction')
        ranks.append(rank_batch(scores, y))
    return torch.cat(ranks).cpu().numpy()


