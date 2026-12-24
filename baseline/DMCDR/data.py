"""Load the four original HorizonRec splits without rebuilding the holdouts."""
from pathlib import Path
import pickle
import hashlib
import numpy as np


# Low-ID domain, high-ID domain, ID boundary, high-ID domain size, target is low
SPECS = {
    'game-toy': ('toy', 'game', 37868, 11735, True),
    'toy-game': ('toy', 'game', 37868, 11735, False),
    'douban_music_book': ('douban_book', 'douban_music', 50448, 36504, True),
    'douban_book_music': ('douban_book', 'douban_music', 50448, 36504, False),
}


TEST_HISTORY = 'before_test_event_v1'


class SequenceReader(pickle.Unpickler):
    def find_class(self, module, name):
        raise ValueError('dataset.pkl must contain plain Python values only')


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Histories:
    """Ragged sequences with user 0 reserved for padding."""
    def __init__(self, histories, count):
        self.count = count
        sizes = np.array([len(h) for h in histories], dtype=np.int64)
        self.starts = sizes.cumsum() - sizes
        self.sizes = sizes
        self.active = np.flatnonzero(sizes)
        self.items = np.array([i for h in histories for i in h], dtype=np.int64)
        if self.items.size and (self.items.min() < 1 or self.items.max() > count):
            raise ValueError('Missing training events or invalid item IDs')


class HorizonData:
    def __init__(self, root, name, spec=None):
        lo, hi, border, upper, target_low = spec or SPECS[name]
        self.name = name
        self.path = Path(root) / name
        self.target_name, self.source_name = (lo, hi) if target_low else (hi, lo)
        self.target_low = target_low
        self.border = border
        file = self.path / 'dataset.pkl'
        with file.open('rb') as stream:
            raw = SequenceReader(stream).load()
        self.hashes = {file.name: fingerprint(file)}
        self.n_users = raw['umap']
        ids = range(1, self.n_users + 1)
        if raw['smap'] != border+upper or any(
                set(raw[k]) != set(ids) for k in ('train','mix_train','val','test','mix_val','mix_test')):
            raise ValueError('Unexpected item space or user IDs for ' + name)
        src, tgt = [[]], [[]]
        test_src, test_tgt = [[]], [[]]
        val, test = [], []
        self.trimmed = 0
        events = []
        def is_target(i):
            return (i <= border) == target_low
        def local(i):
            if not 1 <= i <= border + upper:
                raise ValueError('Invalid global ID')
            return i if i <= border else i - border
        for uid in ids:
            train = raw['train'][uid]
            if not train:
                raise ValueError('Every user needs a target train history')
            # Locate the last training event by occurrence, never by last matching ID.
            # Some Amazon mix_train rows include repeated holdout IDs at the end.
            history = []
            seen = 0
            mixed = raw['mix_train'][uid]
            for j, iid in enumerate(mixed):
                if is_target(iid):
                    if iid != train[seen]:
                        raise ValueError('Target order differs for user %s' % uid)
                    # Both prefix lengths exclude the current positive.
                    events.append((uid, len(history), seen, local(iid)))
                    seen += 1
                    if seen == len(train):
                        self.trimmed += len(mixed)-1-j
                        break
                else:
                    history.append(local(iid))
            if seen != len(train):
                raise ValueError('Incomplete mix_train for user %s' % uid)
            src.append(history)
            tgt.append([local(i) for i in train])
            for split, dest in [('val',val),('test',test)]:
                label = raw[split][uid]
                if len(label) != 1 or not is_target(label[0]):
                    raise ValueError('Expected one target-domain answer per user')
                dest.append(local(label[0]))
            # Holdout events can already occur in mix_train. Stop at the second
            # target event after training, even if mix_test duplicates that event.
            suffix = list(mixed[j+1:]) + list(raw['mix_val'][uid]) + list(raw['mix_test'][uid])
            extra_source = []
            saw_val = False
            for iid in suffix:
                if not is_target(iid):
                    extra_source.append(local(iid))
                    continue
                if local(iid) != (test[-1] if saw_val else val[-1]):
                    raise ValueError('Unexpected holdout order for user %s' % uid)
                if saw_val:
                    break
                saw_val = True
            else:
                raise ValueError('Incomplete mixed holdouts for user %s' % uid)
            test_src.append(history + extra_source)
            test_tgt.append(tgt[-1] + [val[-1]])
        self.events = np.asarray(events, dtype=np.int64)
        self.source = Histories(src, upper if target_low else border)
        self.target = Histories(tgt, border if target_low else upper)
        self.has_source = self.source.sizes[1:] > 0
        self.test_history = dict(source=Histories(test_src, self.source.count),
                                 target=Histories(test_tgt, self.target.count))
        self.test_has_source = self.test_history['source'].sizes[1:] > 0
        self.val = np.asarray(val, dtype=np.int64)
        self.test = np.asarray(test, dtype=np.int64)
        self.meta = dict(users=self.n_users, overlap=int(self.has_source.sum()),
                         test_overlap=int(self.test_has_source.sum()),
                         source_items=self.source.count, target_items=self.target.count,
                         source_events=len(self.source.items), target_events=len(self.target.items),
                         trimmed_mix_suffix_events=self.trimmed)

    def pretrained(self):
        import torch
        self.hashes = {'dataset.pkl': self.hashes['dataset.pkl']}

        def read(filename, count):
            path = self.path / filename
            if not path.is_file():
                raise FileNotFoundError('Missing pretrained checkpoint: ' + str(path))
            self.hashes[path.name] = fingerprint(path)
            state = torch.load(str(path), weights_only=True, map_location='cpu')
            if not isinstance(state, dict):
                raise ValueError('Expected a full SASRec state_dict in ' + str(path))
            table = state.get('item_emb.weight')
            if (not isinstance(table, torch.Tensor) or not table.is_floating_point()
                    or table.shape != (count+1, 64) or not torch.isfinite(table).all()):
                raise ValueError('Invalid item_emb.weight in ' + str(path))
            for key, value in state.items():
                if not isinstance(value, torch.Tensor) or not torch.isfinite(value).all():
                    raise ValueError('Invalid tensor %s in %s' % (key, path))
            print('Pretrain:', path, len(state), 'tensors, sha256:', self.hashes[path.name])
            return state

        return dict(source=read('ce_' + self.source_name + '.pth', self.source.count),
                    target=read('ce_' + self.target_name + '.pth', self.target.count))
