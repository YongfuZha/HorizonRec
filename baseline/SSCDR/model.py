"""User-overlap SSCDR for HorizonRec. Adapted from RUCAIBox/RecBole-CDR
(recBole_cdr/model/cross_domain_recommender/sscdr.py, Zihan Lin, MIT).
See LICENSE for attribution.
"""
import torch
from torch import nn


def normalize(x):
    # Upstream divides by the squared norm when it exceeds one.
    return x / x.square().sum(dim=-1, keepdim=True).clamp_min(1.0)


class DistanceRanker(nn.Module):
    def full_sort_predict(self, users, has_source, items, *, test=False):
        q = self.user_vectors(users, has_source, test=test)
        return 2.0 * (q @ items.T) - q.square().sum(1, keepdim=True) - items.square().sum(1)


class Timeline(nn.Module):
    """Index prefixes by occurrence, never by searching for an item ID."""
    def __init__(self, domain, length=200):
        super().__init__()
        self.register_buffer('items', torch.from_numpy(domain.items), persistent=False)
        self.register_buffer('starts', torch.from_numpy(domain.starts), persistent=False)
        self.register_buffer('ends', torch.from_numpy(domain.starts + domain.sizes), persistent=False)
        self.register_buffer('offsets', torch.arange(-length, 0), persistent=False)

    def forward(self, users, stop=None):
        if stop is None:
            stop = self.ends[users]
        idx = stop[:, None] + self.offsets
        return self.items[idx.clamp_min(0)].masked_fill(idx < self.starts[users, None], 0)


class JointSSCDR(DistanceRanker):
    """Train SASRec encoders with metric learning and semi-supervised mapping."""
    def __init__(self, data, settings):
        super().__init__()
        from sasrec import SASRec
        dim, hidden = settings['dim'], settings['hidden']
        self.target_weight = settings['target_weight']
        self.mixed_weight = settings['mixed_weight']
        self.lam = settings['lam']
        # Old saved configurations retain their original distance scorer.
        self.residual = settings.get('ranking') == 'target_residual_ce'
        self.full_ce = self.residual or settings.get('ranking') == 'no_target_residual_ce'
        if self.full_ce:
            if not self.residual and self.target_weight != 0:
                raise ValueError('The no-residual run requires target_weight=0')
            self.mix_offset = 0 if data.target_low else data.border
            self.register_buffer('fusion_weight', torch.tensor(float(self.target_weight)))
        self.triplet = nn.TripletMarginLoss(margin=settings['margin'])
        names = ('source', 'target', 'mixed')
        self.history = nn.ModuleDict({k: Timeline(getattr(data,k)) for k in names})
        self.test_history = nn.ModuleDict({k: Timeline(data.test_history[k]) for k in names})
        self.encoders = nn.ModuleDict({
            k: SASRec(getattr(data,k).count, dim, dropout=settings['dropout']) for k in names})
        self.mapping = nn.Sequential(nn.Linear(dim,hidden), nn.Tanh(), nn.Linear(hidden,dim), nn.Tanh())
        self.mix_projection = nn.Linear(dim, dim, bias=False)

    @property
    def target_item(self):
        return self.encoders['target'].item_emb

    @torch.no_grad()
    def load_pretrained(self, states):
        for name, encoder in self.encoders.items():
            state = states[name]
            if not isinstance(state, dict):
                raise ValueError('Expected a full SASRec state_dict for ' + name)
            try:
                encoder.load_state_dict(state, strict=True)
            except RuntimeError as exc:
                raise RuntimeError('Invalid %s SASRec checkpoint: %s' % (name, exc)) from exc
            encoder.item_emb.weight[0].zero_()
            print('Trainable', name, 'full SASRec', len(state), 'tensors', flush=True)

    def raw_encode(self, name, users, stop=None, *, test=False):
        timeline = self.test_history if test else self.history
        ids = timeline[name](users, stop)
        return self.encoders[name](ids)

    def encode(self, name, users, stop=None, *, test=False):
        return nn.functional.normalize(self.raw_encode(name, users, stop, test=test), dim=-1)

    def mix_logits(self, mixed):
        # Target IDs are local, whereas the mixed embedding table uses global IDs.
        start = self.mix_offset + 1
        end = start + self.target_item.num_embeddings - 1
        return mixed @ self.encoders['mixed'].item_emb.weight[start:end].T

    def branches(self, users, training_pair=False, *, test=False, return_raw=False):
        if training_pair and test:
            raise ValueError('Training pairs cannot use test history')
        def branch(name):
            stop = None
            if training_pair and name != 'source':
                stop = self.history[name].ends[users] - 1
            return self.raw_encode(name, users, stop, test=test)
        target_raw = branch('target')
        target = nn.functional.normalize(target_raw, dim=-1)
        mapped = self.mapping(nn.functional.normalize(branch('source'), dim=-1))
        mixed = branch('mixed')
        mapped = torch.lerp(mapped, self.mix_projection(nn.functional.normalize(mixed, dim=-1)), self.mixed_weight)
        if return_raw:
            return mapped, target, target_raw, mixed
        return mapped, target

    def representations(self, users, has_source=None, *, training_pair=False, test=False):
        mapped, target, raw, _ = self.branches(users, training_pair, test=test, return_raw=True)
        # Match the scale of the mapped vector to the target SASRec output.
        projected = nn.functional.normalize(mapped, dim=-1) * raw.norm(dim=-1, keepdim=True).detach()
        if has_source is not None:
            projected = torch.where(has_source[:, None], projected, raw)
        return projected, raw, mapped, target

    def target_vector(self, projected, raw, weight):
        # HorizonRec Eq. 18-19, with the SSCDR mapping as the transfer representation.
        return torch.lerp(projected, raw, weight) if self.residual else projected

    def target_logits(self, projected, raw, weight):
        return self.target_vector(projected, raw, weight) @ self.target_item.weight[1:].T

    def full_sort_predict(self, users, has_source, items, *, test=False):
        if not self.full_ce:
            return super().full_sort_predict(users, has_source, items, test=test)
        projected, raw, _, _ = self.representations(users, has_source, test=test)
        return self.target_logits(projected, raw, self.fusion_weight)

    def user_vectors(self, users, has_source, *, test=False):
        if self.full_ce:
            projected, raw, _, _ = self.representations(users, has_source, test=test)
            return self.target_vector(projected, raw, self.fusion_weight)
        mapped, target = self.branches(users, test=test)
        fused = torch.lerp(mapped, target, self.target_weight)
        return normalize(torch.where(has_source[:,None], fused, target))

    def forward(self, phase, users, pos, neg, index, target_neg=None):
        if phase in ('SOURCE','TARGET'):
            name = phase.lower()
            if self.full_ce and phase == 'TARGET':
                q = self.raw_encode(name, users, index)
                return nn.functional.cross_entropy(q @ self.target_item.weight[1:].T, pos - 1)
            q = self.encode(name, users, index)
            items = self.encoders[name].item_emb
            return self.triplet(q, normalize(items(pos)), normalize(items(neg)))
        if phase != 'OVERLAP':
            raise ValueError(phase)
        if self.full_ce:
            projected, raw, mapped, target = self.representations(users, training_pair=True)
        else:
            mapped, target = self.branches(users, training_pair=True)
        supervised = nn.functional.mse_loss(mapped, target)
        source = self.encoders['source'].item_emb
        auxiliary = self.triplet(target, normalize(self.mapping(source(pos))),
                                 normalize(self.mapping(source(neg))))
        # index is the local ID of the last target training item in this phase.
        if self.full_ce:
            ranking = nn.functional.cross_entropy(self.target_logits(projected, raw, self.fusion_weight), index - 1)
            return supervised + self.lam * auxiliary + ranking
        fused = normalize(torch.lerp(mapped, target, self.target_weight))
        ranking = self.triplet(fused, normalize(self.target_item(index)),
                               normalize(self.target_item(target_neg)))
        return supervised + self.lam * auxiliary + ranking
