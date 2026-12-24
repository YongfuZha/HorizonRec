"""Train and evaluate DMCDR on the unmodified HorizonRec files."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import random
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from data import SPECS, HorizonData, TEST_HISTORY
from model import DMCDR
from metrics import evaluate, metrics, KS

HERE = Path(__file__).resolve().parent
LOCAL_DATA = Path(os.getenv('HORIZON_DATA', HERE.parent / 'HorizonRec' / 'data'))
TARGET_WEIGHTS = {
    'game-toy': 0.8, 'toy-game': 0.8,
    'douban_book_music': 0.9, 'douban_music_book': 0.9,
}


def target_weight_for(args, name):
    # Resolve per direction without changing the shared arguments for --dataset all.
    if args.target_weight is not None:
        return args.target_weight
    return TARGET_WEIGHTS[name]


def dump(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, default=str),
                   encoding='utf-8')
    tmp.replace(path)


def write_csv(path, rows):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
    tmp.replace(path)


def summarize(out, results):
    for field,filename in [('test','summary'),('test_batch_mean','batch_mean')]:
        runs, summary = [],[]
        for name, records in results.items():
            if not records:
                continue
            for r in records:
                runs.append(dict(dataset=name,seed=r['config']['seed'],epoch=r['best_epoch'],
                                 val_ndcg10=r['val']['NDCG@10'], **r[field]))
            for stat in (['mean','std'] if len(records)>1 else ['mean']):
                row = dict(dataset=name,seeds=len(records),stat=stat)
                for k in KS:
                    for metric in ['HR@%d'%k,'NDCG@%d'%k]:
                        x = np.array([r[field][metric] for r in records])
                        row[metric] = x.mean() if stat=='mean' else x.std(ddof=1)
                summary.append(row)
        write_csv(out/(filename+'_seeds.csv'),runs)
        write_csv(out/(filename+'.csv'),summary)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-root', type=Path, default=LOCAL_DATA)
    p.add_argument('--out', type=Path, default=HERE/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S'))
    p.add_argument('--dataset', choices=['all', *SPECS], default='all')
    p.add_argument('--user-encoder', choices=['sasrec','id'], default='sasrec')
    p.add_argument('--target-weight', '--w', type=float, default=None,
                   help='Override all selected directions (defaults: Amazon 0.8, Douban 0.9)')
    p.add_argument('--seeds', nargs='+', type=int, default=[2025])
    p.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--epochs', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--eval-batch-size', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--encoder-lr', type=float, default=5e-5)
    p.add_argument('--item-lr', type=float, default=1e-4)
    p.add_argument('--dropout', type=float, default=.2)
    p.add_argument('--steps', type=int, default=32)
    p.add_argument('--eta', type=float, default=.3)
    p.add_argument('--lam', type=float, default=.1)
    p.add_argument('--guidance', type=float, default=1.)
    p.add_argument('--p-uncond', type=float, default=.1)
    p.add_argument('--keep-model', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.target_weight is None and args.user_encoder == 'id':
        args.target_weight = 0.
    if args.target_weight is not None and not 0 <= args.target_weight <= 1:
        p.error('Target weight must be in [0,1]')
    if args.user_encoder == 'id' and args.target_weight != 0:
        p.error('A target history residual requires --user-encoder sasrec')
    if min(args.epochs,args.batch_size,args.eval_batch_size,args.steps) < 1:
        p.error('Epochs, batch sizes and diffusion steps must be positive')
    if not all(np.isfinite(x) and x>0 for x in (args.lr,args.encoder_lr,args.item_lr)):
        p.error('Learning rates must be positive and finite')
    if not 0 < args.eta <= 1 or not 0 <= args.p_uncond < 1 or not 0 <= args.dropout < 1:
        p.error('Invalid noise scale or dropout probability')
    if not all(np.isfinite(x) and x>=0 for x in (args.lam,args.guidance)):
        p.error('Invalid diffusion loss or guidance weight')
    if len(set(args.seeds))!=len(args.seeds) or not all(0<=s<2**32 for s in args.seeds):
        p.error('Use distinct nonnegative 32-bit seeds')
    return args


def optimizer_for(model, args):
    groups = {'encoder': [], 'item': [], 'other': []}
    for name, param in model.named_parameters():
        if name.endswith('item_emb.weight') or name == 'items.weight':
            groups['item'].append(param)
        elif name.startswith(('source.', 'target.')):
            groups['encoder'].append(param)
        else:
            groups['other'].append(param)
    return torch.optim.Adam([dict(params=groups['encoder'], lr=args.encoder_lr),
                             dict(params=groups['item'], lr=args.item_lr),
                             dict(params=groups['other'], lr=args.lr)], betas=(.9,.98))


def train(data, weights, args, seed):
    path = args.out / data.name / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    settings = {k:v for k,v in vars(args).items()
                if k not in ('out','data_root','dataset','seeds','resume')}
    settings.update(target_weight=target_weight_for(args, data.name),
                    test_history=TEST_HISTORY, task='next_item_full_ce', version=2)
    cfg = dict(settings=settings, seed=seed, dataset=data.name, hashes=data.hashes,
               torch=str(torch.__version__), numpy=np.__version__)
    result_file = path/'result.json'
    if result_file.exists():
        record = json.loads(result_file.read_text(encoding='utf8'))
        if (args.resume and record['config']==cfg and (path/'ranks.npz').exists()
                and (path/'history.csv').exists() and (not args.keep_model or (path/'best.pt').exists())):
            return record
        raise FileExistsError('Choose a new output directory or resume identical runs: '+str(path))
    if (path/'best.pt').exists():
        raise FileExistsError('Unmatched checkpoint in '+str(path))
    start = time.monotonic()
    random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = DMCDR(data, settings)
    model.load_pretrained(weights)
    model.to(args.device)
    optimizer = optimizer_for(model,args)
    # A sequence user needs a target prefix. ID users can learn from the first event.
    rows = data.events if model.by_id else data.events[data.events[:,2]>0]
    if not len(rows):
        raise ValueError('No eligible training events')
    best = -1.
    log = []
    for epoch in range(1,args.epochs+1):
        model.train()
        totals = torch.zeros(3,device=args.device)
        events = torch.as_tensor(rows[rng.permutation(len(rows))],device=args.device)
        for batch in events.split(args.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss,rec,diff = model(*batch.unbind(1))
            loss.backward()
            optimizer.step()
            totals += torch.stack((loss.detach(),rec,diff))*len(batch)
        avg = (totals/len(rows)).tolist()
        if not np.isfinite(avg).all():
            raise FloatingPointError('Non-finite training loss')
        ranks = evaluate(model,data,'val',args.eval_batch_size,seed)
        val = metrics(ranks)
        log.append(dict(phase='DIFFUSION',epoch=epoch,loss=avg[0],rec=avg[1],diffusion=avg[2],
                        val_ndcg10=val['NDCG@10'],val_hr10=val['HR@10']))
        write_csv(path/'history.csv',log)
        if val['NDCG@10'] > best:
            best, best_epoch, best_rank = val['NDCG@10'], epoch, ranks
            state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        print(data.name,seed,log[-1],flush=True)
    model.load_state_dict(state)
    test = evaluate(model,data,'test',args.eval_batch_size,seed)
    if args.keep_model:
        torch.save(state,path/'best.pt')
    np.savez_compressed(path/'ranks.npz',uid=np.arange(1,data.n_users+1),val=best_rank,test=test,
                        has_source=data.has_source,test_has_source=data.test_has_source)
    record = dict(config=cfg,data=dict(data.meta,training_examples=len(rows)),best_epoch=best_epoch,
                  val=metrics(best_rank),test=metrics(test),test_batch_mean=metrics(test,args.batch_size),
                  seconds=time.monotonic()-start)
    dump(result_file,record)
    print(data.name,seed,'best epoch',best_epoch,'test',record['test'],flush=True)
    return record


def main():
    args = parse_args()
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    print('Output',args.out,'Device',args.device,flush=True)
    results = {}
    for name in (SPECS if args.dataset=='all' else [args.dataset]):
        print(name,'Target weight',target_weight_for(args,name),flush=True)
        data = HorizonData(args.data_root,name)
        weights = data.pretrained()
        results[name] = []
        for seed in args.seeds:
            results[name].append(train(data,weights,args,seed))
            summarize(args.out,results)


if __name__ == '__main__':
    main()


