"""
Training and evaluating the scoring model (Section 3.3 in the paper)

This script trains and evaluates the ordinal logistic regression scoring model 
using the featurized responses.
"""
import argparse
import os
import json
import pandas as pd
import pickle
import numpy as np
from collections import Counter

from mord import LogisticIT as OrdLogisticRegression

from sklearn.metrics import (
    cohen_kappa_score, accuracy_score, make_scorer
)

from analyticscore.const import DATA_DIR, COMP_DIR, FEATURIZED_DIR, ROOT_DIR

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split-name', type=str, default='cv1')
    parser.add_argument('--models', type=str, nargs='+',
                        help='list of models to evaluate')
    args = parser.parse_args()

    with open(os.path.join(ROOT_DIR, 'component_config.json')) as f:
        component_config = json.load(f)

    for dnum in range(1, 11):
        dname = f'asap_{dnum:02d}'
        for model in args.models:
            print(model)
            comp_list = component_config[dname]
            scale = ['A', 'B', 'C']
            scale_to_int = {s: i for i, s in enumerate(scale)}

            split_fname = os.path.join(DATA_DIR, dname, 'splits', f'{args.split_name}.pkl')
            df_path = os.path.join(DATA_DIR, dname, 'df.csv')

            with open(split_fname, 'rb') as f:
                sid_splits = pickle.load(f)
            df = pd.read_csv(df_path)

            stmts_dict = {}
            all_stmts = []
            for comp_name in comp_list:
                path = os.path.join(COMP_DIR, dname, f'{comp_name}.json')
                with open(path, 'r') as f:
                    stmts_dict[comp_name] = json.load(f)
                all_stmts.extend(stmts_dict[comp_name])
            stmt_to_idx = {stmt: idx for idx, stmt in enumerate(all_stmts)}

            dataset = {}
            label = {}
            for split in ['train', 'valid', 'test']:
                data_dict = {}
                error_cnt = 0
                for sid in sid_splits[split]:
                    data_dict[sid] = {}
                    for comp_name in comp_list:
                        # path = os.path.join(FEATURIZED_DIR, f'{dname}_{model}', str(sid), comp_name, 'out.json')
                        # with open(path, 'r') as f:
                        #     data_dict[sid].update(json.load(f))
                        path = os.path.join(FEATURIZED_DIR, f'{dname}_{model}', str(sid), comp_name, 'all_responses.json')
                        if not os.path.isfile(path):
                            error_cnt += 1
                            continue
                        with open(path, 'r') as f:
                            results = json.load(f)
                            for stmt, response_lst in results.items():
                                explicits = []
                                for response in response_lst:
                                    explicits.append(response['Answer'])
                                explicit_counter = Counter(explicits)
                                val = explicit_counter.most_common(1)[0][0]
                                data_dict[sid][stmt] = val
                # print(f'split {split} error count: {error_cnt}')

                data_mat = np.zeros((len(data_dict), len(all_stmts)*len(scale)))
                for idx, sid in enumerate(sid_splits[split]):
                    data = data_dict[sid]
                    for comp_name in comp_list:
                        for stmt, score in data.items():
                            data_mat[idx, stmt_to_idx[stmt]*len(scale)+scale_to_int[score]] = 1
                dataset[split] = data_mat
                label[split] = np.array([df[df.Id == sid].iloc[0].Score1 for sid in sid_splits[split]])

            train_X, train_y = dataset['train'], label['train']
            # val_X, val_y = dataset['valid'], label['valid']
            test_X, test_y = dataset['test'], label['test']

            scorer = make_scorer(cohen_kappa_score, weights='quadratic')
            class_cnt = Counter(train_y)
            class_weight = dict((k,sum(class_cnt.values())/v) for k,v in class_cnt.items())
            sample_weight = np.array([class_weight[y] for y in train_y])
            sample_weight = sample_weight / sample_weight.sum()

            model = OrdLogisticRegression()
            model = model.fit(train_X, train_y)
            test_pred = model.predict(test_X)
            test_kappa = cohen_kappa_score(test_y, test_pred,
                                        weights='quadratic')
            test_acc = accuracy_score(test_y, test_pred)
            print(f'asap_{dnum:02d} ordlogit: test_kappa: {test_kappa:.4f}, test_acc: {test_acc:.4f}')


        print()