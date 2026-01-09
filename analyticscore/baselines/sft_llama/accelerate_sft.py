import os
import pickle
import pandas as pd
import argparse
import json
import shutil

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from analyticscore.const import DATA_DIR

from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from datasets import Dataset, DatasetDict
from bitsandbytes.nn import Linear8bitLt
from accelerate import Accelerator
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EarlyStoppingCallback
)
from sklearn.metrics import accuracy_score, cohen_kappa_score

OUT_DIR = os.path.join(os.path.dirname(__file__), 'out')
# import transformers
# transformers.logging.set_verbosity_info()


MODEL_NAME = {
    'llama-8b': 'meta-llama/Meta-Llama-3.1-8B',
    'llama-8b-instruct': 'meta-llama/Meta-Llama-3.1-8B-Instruct',
    'llama-70b': 'meta-llama/Meta-Llama-3.3-70B-Instruct',
    'mistral-7b': 'mistralai/Mistral-7B-v0.3',
    'mistral-7b-instruct': 'mistralai/Mistral-7B-Instruct-v0.3',
    'gemma-9b': 'google/gemma-2-9b',
    'gemma-9b-instruct': 'google/gemma-2-9b-it',
    'gemma-27b': 'google/gemma-2-27b',
    'gemma-27b-instruct': 'google/gemma-2-27b-it',
    'deberta': 'microsoft/deberta-v3-base',
    'bert': 'google-bert/bert-base-uncased',
    'electra': 'google/electra-large-discriminator',
    'roberta': 'FacebookAI/roberta-large'
}

def compute_metrics(eval_pred):
    logits = eval_pred.predictions
    labels = eval_pred.label_ids
    predictions = np.argmax(logits, axis=-1)
    return {
        'acc': accuracy_score(labels, predictions),
        'qwk': cohen_kappa_score(labels, predictions, weights='quadratic')
    }

def get_data(args, tokenizer):
    data_rows = []
    df_fname = os.path.join(DATA_DIR, args.dname, 'df.csv')
    df = pd.read_csv(df_fname)

    # metadata
    problem_path = os.path.join(DATA_DIR, 'metadata', 'problems', f'{args.dname}.txt')
    with open(problem_path) as f:
        problem = f.read()
    rubric_path = os.path.join(DATA_DIR, 'metadata', 'rubric', f'{args.dname}.txt')
    with open(rubric_path) as f:
        rubric = f.read()

    num_labels = len(df.Score1.unique())

    split_fname = os.path.join(DATA_DIR, args.dname, 'splits', f'{args.split_name}.pkl')
    with open(split_fname, 'rb') as f:
        sids = pickle.load(f)

    datasets = {}
    for split in ['train', 'valid', 'test']:
        data_rows = []
        for sid in sids[split]:
            row = df[df.Id == sid].iloc[0]
            data_rows.append({
                'text': row.EssayText,
                'labels': row.Score1
            })
        datasets[split] = Dataset.from_pandas(pd.DataFrame(data_rows))
    datasets = DatasetDict(datasets)

    def _fill_input_template(dname, text):
        # problem = PROBLEM_PROMPTS[dname]
        input_str = ''
        if args.include_problem:
            input_str += problem
        if args.include_rubric:
            input_str += rubric
        input_str += f'Student Response: {text}\n'
        return input_str

    def _preprocessing_function(row):
        formatted_texts = [_fill_input_template(args.dname, text) for text in row['text']]
        result = tokenizer(
            formatted_texts,
            truncation=True,
            max_length=512,
            padding='max_length',
            add_special_tokens=True
        )
        return result
    
    tokenized_datasets = datasets.map(
        _preprocessing_function,
        batched=True,
        remove_columns=['text'],
    )
    tokenized_datasets.set_format('torch', output_all_columns=True)
    return tokenized_datasets, num_labels

def main(args):
    accelerator = Accelerator()
    print(accelerator.state)

    model_name = args.model
    if args.include_rubric:
        model_name += '-rubric'
    if args.include_problem:
        model_name += '-problem'

    out_dirname = os.path.join(OUT_DIR, args.dname, model_name)
    if accelerator.is_main_process:
        if os.path.exists(out_dirname):
            if args.overwrite:
                print('removing existing directory...')
                shutil.rmtree(out_dirname)
            else:
                raise ValueError(f'{out_dirname} already exists. Use --overwrite to overwrite.')
        os.makedirs(out_dirname)
    accelerator.wait_for_everyone()

    model_name = MODEL_NAME[args.model]

    print('loading tokenizer...')
    tokenizer = AutoTokenizer.from_pretrained(model_name, add_prefix_space=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token

    print('loading dataset...')
    datasets, num_labels = get_data(args, tokenizer)

    print('loading model...')
    if args.quantize:
        quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=num_labels,
            quantization_config=quantization_config,
            torch_dtype=torch.float32
        )
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.use_cache = False
        model.config.pretraining_tp = 1

        model = prepare_model_for_kbit_training(model)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_labels)

    if args.lora:
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules = ['q_proj', 'k_proj', 'v_proj', 'o_proj'],
            bias='none',
            task_type='SEQ_CLS'
        )
        model = get_peft_model(model, lora_config)

    training_args = TrainingArguments(
        output_dir=out_dirname,
        learning_rate=args.lr,
        per_device_train_batch_size=args.train_batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        num_train_epochs=args.epochs,
        weight_decay=0.01,
        label_names=['labels'],
        eval_strategy='epoch',
        save_strategy='epoch',
        # logging_steps = 10,
        # eval_strategy='steps',
        # eval_steps=40,
        eval_accumulation_steps=8,
        metric_for_best_model='qwk',
        load_best_model_at_end=True,
        seed=args.seed,
        remove_unused_columns=False,
        auto_find_batch_size=True,
        ddp_find_unused_parameters=False
    )
    collate_fn = DataCollatorWithPadding(tokenizer=tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=datasets['train'],
        eval_dataset=datasets['valid'],
        # processing_class=tokenizer,
        tokenizer=tokenizer,
        data_collator=collate_fn,
        callbacks=[
            EarlyStoppingCallback(early_stopping_patience=5, early_stopping_threshold=1e-3)
        ],
        compute_metrics=compute_metrics,
    )

    trainer.train()
    test_results = trainer.evaluate(eval_dataset=datasets['test'])
    with open(os.path.join(out_dirname, 'test_results.json'), 'w') as f:
        json.dump(test_results, f, indent=4)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--dname', type=str, required=True)
    parser.add_argument('--include-rubric', action='store_true')
    parser.add_argument('--include-problem', action='store_true')
    parser.add_argument('--split-name', type=str, default='cv1')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--train-batch-size', type=int, default=16)
    parser.add_argument('--eval-batch-size', type=int, default=16)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--lora', action='store_true')
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--lora-alpha', type=int, default=8)
    parser.add_argument('--lora-dropout', type=float, default=0.05)
    parser.add_argument('--quantize', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    main(args)