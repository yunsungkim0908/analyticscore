import os
import json
from pprint import pprint
import pickle
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset

from analyticscore.const import DATA_DIR, COMP_DIR, FEATURIZED_DIR

def batch_to_device(batch, device):
    batch = {
        k:v.to(device) if isinstance(v, torch.Tensor) else v
        for k,v in batch.items()
    }
    return batch

class ASAPDataset(Dataset):
    def __init__(self, dname, split, split_name,
                 n_each=None, feat_model='gpt-4o-mini', truncate=None,
                 attr_names=[], attr_subset=[], per_item=False):
        self.dname = dname
        self.truncate = truncate
        feat_name = f'{dname}_{feat_model}'
        path = os.path.join(DATA_DIR, dname, 'df.csv')
        split_fname = os.path.join(DATA_DIR, dname, 'splits', f'{split_name}.pkl')
        with open(split_fname, 'rb') as f:
            sid_splits = pickle.load(f)
        if split in ['train', 'valid', 'test']:
            sid_list = sid_splits[split]
        elif split == 'train+valid':
            sid_list = np.concatenate([sid_splits['train'], sid_splits['valid']])

        agree_scale = []
        rubrics = []
        features = {}
        for attr_name in attr_names:
            attr_path = os.path.join(COMP_DIR, dname, f'{attr_name}.json')
            with open(attr_path) as f:
                attr_dict = json.load(f)
                rubrics.extend([
                    r['attribute_description'] for r in attr_dict['attr']
                    if r['attribute_description'] in attr_subset \
                        or len(attr_subset) == 0
                ])
                if len(agree_scale) == 0:
                    agree_scale = attr_dict['scale']
                else:
                    assert agree_scale == attr_dict['scale']

            # remove duplicate rubrics
            rubrics = list(set(rubrics))
            print(f'{attr_name}: {len(attr_dict["attr"])} rubrics')

        for sid in sid_list:
            features[sid] = {}
            for attr in attr_names:
                fname = os.path.join(
                    FEATURIZED_DIR, feat_name, str(sid), attr, 'out.json'
                )
                with open(fname) as f:
                    item = json.load(f)
                features[sid].update(item)

        if split != 'train':
            n_each = None

        df = pd.read_csv(path)
        df = df[df.Id.isin(sid_list)]
        if n_each is not None:
            df = df.groupby('Score1').sample(n=n_each, random_state=1)

        self.num_rubric_ways = 2 if self.truncate else len(agree_scale)

        self.df = df
        self.num_labels = len(df.Score1.unique())
        self.num_tokens = len(rubrics) * self.num_rubric_ways
        self.sid_list = df.Id.tolist()

        self.rubrics = rubrics
        self.features = features
        self.agree_scale = agree_scale
        self.agree_scale_idx = dict((v,i) for i,v in enumerate(agree_scale))
        self.per_item = per_item

    def __len__(self):
        return len(self.sid_list)

    def __getitem__(self, index):
        df = self.df
        sid = self.sid_list[index]
        row = df[df.Id == sid].iloc[0]

        if self.truncate is not None:
            trunc_threshold = self.agree_scale_idx[self.truncate]
        else:
            trunc_threshold = np.inf

        tokens = []
        for i, rubric in enumerate(self.rubrics):
            # choose median score from list
            scores = [self.agree_scale_idx[s] for s in self.features[sid][rubric]]
            if self.truncate is not None:
                scores = [int(s <= trunc_threshold) for s in scores]
            scale = np.median(scores)
            if self.per_item:
                token = i*self.num_rubric_ways + scale
            else:
                token = scale
            tokens.append(int(token))

        item = {
            'idx': index,
            'sid': int(sid),
            'text': row.EssayText,
            'tokens': tokens,
            'score': row.Score1,
            'score2': row.Score2 if 'Score2' in row else -1
        }
        return item

    @staticmethod
    def collate_fn(batch):
        new_batch = {
            'idx': torch.LongTensor([b['idx'] for b in batch]),
            'sid': torch.LongTensor([b['sid'] for b in batch]),
            'text': [b['text'] for b in batch],
            'tokens': torch.LongTensor([b['tokens'] for b in batch]),
            'score': torch.LongTensor([b['score'] for b in batch])
        }

        # either all entries have score 2 or none of them do
        
        score2_lst = np.array([b['score2'] for b in batch])
        if np.isnan(score2_lst).any() or (score2_lst == -1).any():
            new_batch['score2'] = None
        else:
            new_batch['score2'] = torch.LongTensor(score2_lst)

        return new_batch
    
