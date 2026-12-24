"""Train and evaluate SSCDR on the unmodified HorizonRec files."""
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
from model import JointSSCDR
from metrics import evaluate, metrics, KS

HERE = Path(__file__).resolve().parent
LOCAL_DATA = Path(os.getenv('HORIZON_DATA', HERE.parent / 'HorizonRec' / 'data'))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=LOCAL_DATA)
    parser.add_argument('--out', type=Path, default=HERE/'runs'/datetime.now().strftime('%Y%m%d-%H%M%S'))
    parser.add_argument('--dataset', choices=list(SPECS)+['all'], default='all')
    parser.add_argument('--seeds', nargs='+', type=int, default=[2025])
    parser.add_argument('--epochs', type=int, nargs=3, default=[10,10,10], metavar=('SOURCE','TARGET','OVERLAP'))
    parser.add_argument('--batch-size', type=int, default=512)
    parser.add_argument('--map-batch-size', type=int, default=100)
    parser.add_argument('--eval-batch-size', type=int, default=256)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--dim', type=int, default=64)
    parser.add_argument('--hidden', type=int, default=128)
    parser.add_argument('--margin', type=float, default=1.0)
    parser.add_argument('--lam', type=float, default=0.25)
    parser.add_argument('--target-weight', type=float, default=0.0,
                        help='Zero disables target residuals. Use 0.6 to reproduce the residual run.')
    parser.add_argument('--encoder-lr', type=float, default=0.00005)
    parser.add_argument('--mixed-weight', type=float, default=0.3)
    parser.add_argument('--pretrain', choices=['triple'], default='triple')
    parser.add_argument('--item-lr', type=float, default=0.0001)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--keep-model', action='store_true', help='Save best weights for each seed')
    parser.add_argument('--resume', action='store_true', help='Reuse completed runs with identical configuration and input hashes')
    args=parser.parse_args()
    if min(args.epochs + [args.dim,args.hidden,args.batch_size,args.eval_batch_size,
                          args.map_batch_size,args.threads,args.lr,args.margin]) <= 0 or args.lam < 0:
        parser.error('Use positive sizes, epochs, learning rate and margin, and nonnegative lam')
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= s < 2**32 for s in args.seeds):
        parser.error('Use distinct nonnegative 32-bit seeds')
    if args.dim != 64:
        parser.error('The supplied pretrained item tables have dimension 64')
    if not np.isfinite(args.item_lr) or args.item_lr <= 0:
        parser.error('Use a positive item learning rate')
    if not 0 < args.mixed_weight < 1 or not 0 <= args.target_weight < 1:
        parser.error('Use mixed weight in (0,1) and target weight in [0,1)')
    args.joint_training = True
    if not np.isfinite(args.encoder_lr) or args.encoder_lr <= 0:
        parser.error('Use a positive encoder learning rate')
    if args.target_weight == 0:
        args.ranking = 'no_target_residual_ce'
        args.validation_weights = [0.0]
    else:
        args.ranking = 'target_residual_ce'
        args.validation_weights = list(dict.fromkeys([args.target_weight] + [i/10 for i in range(1,10)]))
    # The same input hashes were previously used for embedding-only initialization.
    args.initialization = 'full_sasrec_all_domains'
    args.test_history = TEST_HISTORY
    if not 0 <= args.dropout < 1:
        parser.error('Use dropout in [0,1)')
    return args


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


def epoch_step(model, phase, data, rng, args, optimizer):
    model.train()
    mapping = phase == 'OVERLAP'
    domain = data.target if phase == 'TARGET' else data.source
    if mapping:
        sampled = data.source.sample(rng, overlap=True)
        sampled = sampled[:, data.target.sizes[sampled[0]] >= 2]
        users = sampled[0]
        last = data.target.starts[users] + data.target.sizes[users] - 1
        samples = np.vstack((sampled, data.target.items[last]))
    else:
        samples = domain.transitions(rng, sample_negative=phase == 'SOURCE')
    if not samples.shape[1]:
        raise ValueError('No eligible training samples for ' + phase)
    triples = torch.as_tensor(samples,device=args.device)
    bs = args.map_batch_size if mapping else args.batch_size
    total = torch.zeros((),device=args.device)
    for chunk in triples.split(bs,dim=1):
        optimizer.zero_grad(set_to_none=True)
        loss = model(phase,*chunk.unbind(0))
        loss.backward()
        optimizer.step()
        total += loss.detach()*chunk.shape[1]
    avg = total.item()/triples.size(1)
    if not np.isfinite(avg):
        raise FloatingPointError(phase + ' loss is not finite')
    return avg


def make_optimizer(model, lr, item_lr, encoder_lr=None):
    if item_lr == 0:
        raise ValueError('Joint item learning rate must be positive')
    items = [encoder.item_emb.weight for encoder in model.encoders.values()]
    encoder = [p for p in model.encoders.parameters() if all(p is not w for w in items)]
    other = list(model.mapping.parameters()) + list(model.mix_projection.parameters())
    return torch.optim.Adam([{'params': other}, {'params': items, 'lr': item_lr},
                             {'params': encoder, 'lr': encoder_lr or lr}],
                            lr=lr, betas=(0.9, 0.98))


def train(data, weights, seed, args):
    path = args.out / data.name / str(seed)
    path.mkdir(parents=True, exist_ok=True)
    result_file = path/'result.json'
    settings = {key:value for key,value in vars(args).items()
                if key not in ('out','data_root','seeds','dataset','resume')}
    config = dict(dataset=data.name, seed=seed, settings=settings,
                  hashes=data.hashes, torch=str(torch.__version__), numpy=np.__version__)
    if result_file.exists():
        record = json.loads(result_file.read_text(encoding='utf-8'))
        if args.resume and record['config'] == config and (path/'ranks.npz').exists() and (
                not args.keep_model or (path/'best.pt').exists()):
            return record
        raise FileExistsError('Use a new --out or --resume with the same settings: ' + str(path))
    start = time.monotonic()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    model = JointSSCDR(data, settings)
    model.load_pretrained(weights)
    model.to(args.device)
    optimizer = make_optimizer(model, args.lr, args.item_lr, args.encoder_lr)
    mix_rank = evaluate(model, data, 'test', args.eval_batch_size, mix_only=True)
    log = []
    best_score = -1.
    for phase, epochs in zip(['SOURCE','TARGET','OVERLAP'], args.epochs):
        for epoch in range(1, epochs+1):
            loss = epoch_step(model,phase,data,rng,args,optimizer)
            row = dict(phase=phase, epoch=epoch, loss=loss, val_ndcg10='', val_hr10='', selected_w='')
            if phase == 'OVERLAP':
                candidates = evaluate(model,data,'val',args.eval_batch_size,
                                      validation_weights=args.validation_weights)
                best_idx = max(range(len(args.validation_weights)),
                               key=lambda i: metrics(candidates[:,i])['NDCG@10'])
                val_rank = candidates[:,best_idx]
                row['selected_w'] = args.validation_weights[best_idx]
                val = metrics(val_rank)
                row.update(val_ndcg10=val['NDCG@10'],val_hr10=val['HR@10'])
                if val['NDCG@10'] > best_score:
                    best_score = val['NDCG@10']
                    best_epoch = epoch
                    best_rank = val_rank
                    state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
                    best_weight = row['selected_w']
                    state['fusion_weight'].fill_(best_weight)
            log.append(row)
            if epoch == epochs or epoch % 10 == 0:
                print(data.name,seed,phase,epoch,'loss=%.5f' % loss,
                      'elapsed=%.1fs' % (time.monotonic()-start),flush=True)
                write_csv(path/'history.csv',log)
    model.load_state_dict(state)
    test_rank = evaluate(model,data,'test',args.eval_batch_size)
    if args.keep_model:
        torch.save(state,str(path/'best.pt'))
    np.savez_compressed(path/'ranks.npz', uid=np.arange(1,data.n_users+1),
                        val=best_rank,test=test_rank,has_source=data.has_source,
                        test_has_source=data.test_has_source,mix_sasrec=mix_rank)
    result = dict(config=config, data=data.meta, best_epoch=best_epoch,
                  val=metrics(best_rank), test=metrics(test_rank), selected_w=best_weight,
                  mix_sasrec=metrics(mix_rank),
                  test_batch_mean=metrics(test_rank,args.batch_size),
                  seconds=time.monotonic()-start)
    dump(result_file,result)
    print(data.name,seed,'best epoch',best_epoch,'test HR@10=%.6f NDCG@10=%.6f' %
          (result['test']['HR@10'],result['test']['NDCG@10']),flush=True)
    return result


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


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    if args.device.startswith('cuda'):
        print(torch.cuda.get_device_name(torch.device(args.device)),flush=True)
    print('Output:',args.out,flush=True)
    results = {}
    datasets = list(SPECS) if args.dataset=='all' else [args.dataset]
    for name in datasets:
        data = HorizonData(args.data_root, name)
        weights = data.pretrained()
        print(name,data.meta,flush=True)
        results[name] = []
        for seed in args.seeds:
            results[name].append(train(data,weights,seed,args))
            summarize(args.out,results)


if __name__ == '__main__':
    main()
