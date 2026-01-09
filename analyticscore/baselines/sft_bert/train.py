import argparse
import os
import json
from dotmap import DotMap
from tqdm import tqdm, trange
import numpy as np
from pprint import pprint
import random
import shutil
import wandb
from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split, ConcatDataset
from sklearn.metrics import (
    classification_report, cohen_kappa_score, accuracy_score,
    pairwise, confusion_matrix
)

from analyticscore.data import ASAPDataset, batch_to_device
from analyticscore.baselines.sft_bert.models import TransformerModel
from analyticscore.const import WANDB_ENTITY, WANDB_PROJECT

OUT_DIR = os.path.join(os.path.dirname(__file__), 'out')

MIN_DELTA=1e-3

LLM={
    'deberta': 'microsoft/deberta-v3-base',
    'bert': 'google-bert/bert-base-uncased',
    'electra': 'google/electra-large-discriminator',
    'roberta': 'FacebookAI/roberta-large'
}

def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if you are using multi-GPU.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def train_eval_loop(args, train_dataset, valid_dataset, model, device, save_dir, prefix):
    tags = [args.dname, f'prefix_{prefix}']
    if args.llm is not None:
        tags.append(args.llm)

    config = {f'train.{k}': v for k,v in vars(args).items()}
    config['train.prefix'] = prefix

    wandb_run = wandb.init(
        project=WANDB_PROJECT,
        entity=WANDB_ENTITY,
        name=f'{args.save_name}_{prefix}',
        config=config,
        tags=tags
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        collate_fn=train_dataset.collate_fn
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.batch_size,
        pin_memory=True,
        collate_fn=train_dataset.collate_fn
    )

    # criterion = nn.CrossEntropyLoss(weight=train_dataset.class_weights).to(device)
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    trials = 0

    best_qwk = -np.inf
    best_acc = None
    best_val_loss = np.inf

    pbar = trange(args.epochs)
    for epoch in pbar:
        model.train()
        train_loss = 0.0
        for batch in tqdm(train_loader, disable=not args.verbose, leave=False):
            batch = batch_to_device(batch, device)

            optimizer.zero_grad()
            pred_logits = model(batch)
            true = batch['score']
            loss = criterion(pred_logits, true)
            # # Compute L1 regularization
            # l1_norm = sum(p.abs().sum() for p in model.classifier.parameters())
            # loss += 1e-2 * l1_norm
            loss.backward()

            optimizer.step()
            train_loss += loss.item()

        pred_lst, true_lst = [], []
        model.eval()
        val_loss = 0
        for batch in tqdm(valid_loader, disable=not args.verbose, leave=False):
            batch = batch_to_device(batch, device)
            with torch.no_grad():
                pred_logits = model(batch)
            pred = torch.argmax(pred_logits, dim=1)

            pred_logits = model(batch)
            true = batch['score']
            loss = criterion(pred_logits, true)
            val_loss += loss.item()

            pred_lst.append(pred.cpu().detach().numpy())
            true_lst.append(batch['score'].cpu().numpy())

        # early stopping if validation loss does not improve in patience tries
        if val_loss - best_val_loss > -MIN_DELTA:
            trials += 1
        else:
            best_val_loss = val_loss
            trials = 0

        if trials == args.patience:
            pbar.close()
            break

        pred = np.concatenate(pred_lst)
        true = np.concatenate(true_lst)

        qwk = cohen_kappa_score(pred, true, weights='quadratic')
        acc = accuracy_score(pred, true)

        if qwk > best_qwk:
            best_qwk = qwk
            best_acc = acc
            model.save(save_dir, f'best_{prefix}')
            perf_fname = os.path.join(save_dir, f'perf_{prefix}.json')
            with open(perf_fname, 'w') as f:
                json.dump({
                    'qwk': best_qwk,
                    'acc': best_acc,
                    'epoch': epoch
                }, f, indent=4)

        wandb.log({
            'train_loss': train_loss,
            'valid_loss': val_loss,
            'qwk': qwk,
            'acc': acc
        })

        pbar.set_postfix(
            run=prefix,
            valid_loss=f'{val_loss:.3f}',
            qwk=f'{qwk:.3f}',
            best_qwk=f'{best_qwk:.3f}',
            best_acc=f'{best_acc:.3f}'
        )

    wandb.finish()
    perf = dict(qwk=best_qwk, acc=best_acc)

    return perf, wandb_run

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dname', type=str, required=True)
    parser.add_argument('--split-name', type=str, default='cv1')
    parser.add_argument('--device', type=int, default=-1)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save-name', type=str, default=None)
    parser.add_argument('--truncate', type=str, default=None)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--patience', type=int, default=None)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--llm', type=str, default=None)
    parser.add_argument('--hidden-dim', type=int, default=32)
    parser.add_argument('--cross-validation', action='store_true', default=False)
    parser.add_argument('--verbose', action='store_true', default=False)
    parser.add_argument('--overwrite', action='store_true', default=False)
    args = parser.parse_args()
    
    # print(LLM[args.llm] if args.llm in LLM else None)

    device = 'cpu' if args.device == -1 else f'cuda:{args.device}'

    if args.seed is not None:
        fix_seed(args.seed)

    save_dir = os.path.join(OUT_DIR, args.save_name)
    print(f'save dir: {save_dir}')
    if os.path.isfile(os.path.join(save_dir, 'perf_test.json')):
        if not args.overwrite:
            print(f'{save_dir} run already exists.')
            return
        print(f'removing directory: {save_dir}')
        shutil.rmtree(save_dir)

    if not os.path.isdir(save_dir):
        os.makedirs(save_dir)
    print(f'run name: {args.save_name}')

    train_dataset = ASAPDataset(
        dname=args.dname,
        split='train',
        split_name=args.split_name,
        truncate=args.truncate,
        per_item=True
    )

    if args.cross_validation:
        cv_folds = random_split(train_dataset, [1/5]*5)

        cv_qwk, cv_acc = [], []
        for i in range(5):
            model = TransformerModel(
                llm=LLM[args.llm],
                num_labels=train_dataset.num_labels,
                hidden_dim=args.hidden_dim,
            ).to(device)

            train_split = ConcatDataset([cv_folds[j] for j in range(5) if j != i])
            valid_split = cv_folds[i]
            train_split.collate_fn = train_dataset.collate_fn
            valid_split.collate_fn = train_dataset.collate_fn

            perf, _ = train_eval_loop(
                args, train_split, valid_split, model, device, save_dir, f'cv{i+1}'
            )

            cv_qwk.append(perf['qwk'])
            cv_acc.append(perf['acc'])

        with open(os.path.join(save_dir, 'perf_cv.json'), 'w') as f:
            json.dump({
                'qwk_mean': np.mean(cv_qwk),
                'qwk_std': np.std(cv_qwk),
                'acc_mean': np.mean(cv_acc),
                'acc_std': np.std(cv_acc)
            }, f, indent=4)

        print(f'CV QWK: {np.mean(cv_qwk):.3f} +/- {np.std(cv_qwk):.3f}')
        print(f'CV ACC: {np.mean(cv_acc):.3f} +/- {np.std(cv_acc):.3f}')

    model = TransformerModel(
        llm=LLM[args.llm],
        num_labels=train_dataset.num_labels,
        hidden_dim=args.hidden_dim,
    ).to(device)

    # evaluation on test set
    valid_dataset = ASAPDataset(
        dname=args.dname,
        split='valid',
        split_name=args.split_name,
        truncate=args.truncate,
        per_item=True
    )

    valid_perf, wandb_run = train_eval_loop(
        args, train_dataset, valid_dataset, model, device, save_dir, 'final'
    )

    print(f'Valid QWK: {valid_perf["qwk"]:.3f}')
    print(f'Valid ACC: {valid_perf["acc"]:.3f}')

    test_dataset = ASAPDataset(
        dname=args.dname,
        split='test',
        split_name=args.split_name,
        truncate=args.truncate,
        per_item=True
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        pin_memory=True,
        shuffle=False,
        collate_fn=test_dataset.collate_fn
    )

    assert(train_dataset.rubrics == test_dataset.rubrics)
    assert(valid_dataset.rubrics == test_dataset.rubrics)

    model = TransformerModel(
        llm=LLM[args.llm],
        num_labels=train_dataset.num_labels,
        hidden_dim=args.hidden_dim,
    ).to(device)

    model.load(save_dir, 'best_final')

    pred_lst, true_lst = [], []
    model.eval()
    for batch in tqdm(test_loader, disable=not args.verbose, leave=False):
        batch = batch_to_device(batch, device)
        with torch.no_grad():
            pred_logits = model(batch)
        pred = torch.argmax(pred_logits, dim=1)

        pred_lst.append(pred.cpu().detach().numpy())
        true_lst.append(batch['score'].cpu().numpy())

    pred = np.concatenate(pred_lst)
    true = np.concatenate(true_lst)

    qwk = cohen_kappa_score(pred, true, weights='quadratic')
    acc = accuracy_score(pred, true)

    print(f'Test QWK: {qwk:.3f}')
    print(f'Test ACC: {acc:.3f}')

    perf_fname = os.path.join(save_dir, 'perf_test.json')
    with open(perf_fname, 'w') as f:
        json.dump({
            'qwk': qwk,
            'acc': acc
        }, f, indent=4)

    summary = {
        'valid_qwk': valid_perf['qwk'],
        'valid_acc': valid_perf['acc'],
        'test_qwk': qwk,
        'test_acc': acc,
    }
    if args.cross_validation:
        summary['cv_qwk'] = np.mean(cv_qwk)
        summary['cv_acc'] = np.mean(cv_acc)

    api = wandb.Api()
    run = api.run(f"{WANDB_ENTITY}/{WANDB_PROJECT}/{wandb_run.id}")
    run.summary.update(summary)

if __name__=='__main__':
    main()