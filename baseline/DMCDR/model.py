"""Preference-guided diffusion for HorizonRec next-item ranking."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from sasrec import SASRec


class Timeline(nn.Module):
    def __init__(self, history):
        super().__init__()
        # One extra leading zero also handles a completely empty source domain.
        self.register_buffer('items', F.pad(torch.from_numpy(history.items), (1, 0)), persistent=False)
        self.register_buffer('starts', torch.from_numpy(history.starts), persistent=False)
        self.register_buffer('sizes', torch.from_numpy(history.sizes), persistent=False)
        self.register_buffer('offsets', torch.arange(-200, 0), persistent=False)

    def forward(self, users, lengths=None):
        if lengths is None:
            lengths = self.sizes[users]
        idx = lengths[:, None] + self.offsets
        return self.items[torch.where(idx >= 0, self.starts[users, None] + idx + 1, 0)]


class DMCDR(nn.Module):
    def __init__(self, data, cfg):
        super().__init__()
        dim = 64
        self.by_id = cfg['user_encoder'] == 'id'
        # Older checkpoints have neither a residual nor a stored fusion weight.
        weight = float(cfg.get('target_weight', 0.))
        if not 0 <= weight <= 1 or (self.by_id and weight != 0):
            raise ValueError('Invalid target history residual weight')
        self.register_buffer('target_weight', torch.tensor(weight), persistent='target_weight' in cfg)
        self.source = SASRec(data.source.count, dropout=cfg['dropout'])
        if self.by_id:
            self.users = nn.Embedding(data.n_users + 1, dim, padding_idx=0)
            self.items = nn.Embedding(data.target.count + 1, dim, padding_idx=0)
        else:
            self.target = SASRec(data.target.count, dropout=cfg['dropout'])
        self.history = nn.ModuleDict({k: Timeline(getattr(data, k)) for k in ('source','target')})
        self.test_history = nn.ModuleDict({k: Timeline(v) for k,v in data.test_history.items()})
        self.null = nn.Parameter(torch.zeros(dim))
        self.drop_cond = cfg['p_uncond']
        self.guidance = cfg['guidance']
        self.steps = cfg['steps']
        self.lam = cfg['lam']
        self.time_net = nn.Sequential(nn.Linear(dim, 2*dim), nn.GELU(), nn.Linear(2*dim, dim))
        self.denoiser = nn.Sequential(nn.Linear(3*dim, 2*dim), nn.GELU(), nn.Linear(2*dim, dim))
        phase = torch.arange(self.steps)[:,None] * torch.exp(torch.linspace(0, -math.log(10000), dim//2))
        self.register_buffer('time_features', torch.cat((phase.sin(), phase.cos()), 1))
        # Official exponential schedule applies eta to each beta before accumulation.
        n = self.steps
        grid = torch.linspace(1, 2*n+1, n, dtype=torch.float64)
        beta = -cfg['eta'] * torch.expm1(-0.1/n - 4.95*grid/(n*n))
        alpha = 1-beta
        abar = alpha.cumprod(0)
        prev = F.pad(abar[:-1], (1,0), value=1.)
        self.register_buffer('signal', abar.sqrt().float())
        self.register_buffer('noise', (1-abar).sqrt().float())
        self.register_buffer('coef_clean', (prev.sqrt()*beta/(1-abar)).float())
        self.register_buffer('coef_state', (alpha.sqrt()*(1-prev)/(1-abar)).float())
        self.register_buffer('sigma', (beta*(1-prev)/(1-abar)).sqrt().float())

    @property
    def target_item(self):
        return self.items if self.by_id else self.target.item_emb

    @torch.no_grad()
    def load_pretrained(self, weights):
        self.source.load_state_dict(weights['source'], strict=True)
        if self.by_id:
            self.items.weight.copy_(weights['target']['item_emb.weight'])
        else:
            self.target.load_state_dict(weights['target'], strict=True)
        self.source.item_emb.weight[0].zero_()
        self.target_item.weight[0].zero_()

    def encode(self, users, src_len=None, tgt_len=None, *, test=False):
        history = self.test_history if test else self.history
        src = history['source'](users, src_len)
        cond = self.source(src, pool=True)
        missing = src[:, -1].eq(0)
        if self.training:
            missing = missing | (torch.rand(users.shape, device=users.device) < self.drop_cond)
        cond = torch.where(missing[:,None], self.null, cond)
        x0 = self.users(users) if self.by_id else self.target(history['target'](users, tgt_len))
        return x0, cond

    def predict_clean(self, state, cond, t):
        time = self.time_net(self.time_features[t])
        return self.denoiser(torch.cat((state, cond, time), dim=-1))

    def scores(self, x):
        return x @ self.target_item.weight[1:].T

    def recommendation_scores(self, denoised, target):
        # HorizonRec Eq. 18, using DMCDR's single guided reconstruction.
        fused = (1 - self.target_weight) * denoised + self.target_weight * target
        return self.scores(fused)

    def forward(self, users, src_len, tgt_len, labels):
        x0, cond = self.encode(users, src_len, tgt_len)
        t = torch.randint(self.steps, users.shape, device=users.device)
        xt = self.signal[t,None]*x0 + self.noise[t,None]*torch.randn_like(x0)
        pred = self.predict_clean(xt, cond, t)
        rec = F.cross_entropy(self.recommendation_scores(pred, x0), labels-1)
        # Keep the reconstruction objective independent of the shortcut.
        diffusion = F.mse_loss(pred, x0)
        return rec + self.lam*diffusion, rec.detach(), diffusion.detach()

    @torch.no_grad()
    def predict(self, users, generator, *, test=False):
        # DMCDR starts from the personalized representation, not pure noise.
        target, cond = self.encode(users, test=test)
        state = target
        both = torch.cat((cond, self.null.expand_as(cond)))
        for i in reversed(range(self.steps)):
            t = users.new_full((2*len(users),), i)
            guided, uncond = self.predict_clean(torch.cat((state,state)), both, t).chunk(2)
            clean = guided + self.guidance*(guided-uncond)
            state = self.coef_clean[i]*clean + self.coef_state[i]*state
            if i:
                z = torch.randn(state.shape, device=state.device, generator=generator)
                state = state + self.sigma[i]*z
        return self.recommendation_scores(state, target)
