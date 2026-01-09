"""
Distilled Response Featurizer (Section 3.2 in the paper)

This script uses the distilled Llama featurizer to featurize student responses 
into human-understandable feature values based on the analytic components 
extracted from the previous step. The precise meaning of each feature value is 
described in FEATURIZER_PROMPT_TEMPLATE.
"""

import pandas as pd
import pickle
import os
import json
import gc
import time
import numpy as np
import traceback
from glob import glob
import argparse
import multiprocessing as mp
from collections import defaultdict, Counter
from itertools import product

from tqdm.autonotebook import tqdm
from analyticscore.const import DATA_DIR, FEATURIZED_DIR, COMP_DIR, DISTILL_DIR
from analyticscore.data.metadata import PROBLEM_PROMPTS

import torch
from accelerate import Accelerator, PartialState
from accelerate.utils import gather_object
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
)

DEFAULT_MODELS = {
    'llama-8b': 'meta-llama/Meta-Llama-3.1-8B-Instruct',
    'llama-70b': 'meta-llama/Llama-3.3-70B-Instruct',
}

FEATURIZER_PROMPT_TEMPLATE = '''Students were asked the following question: ```{prob}```

Here is a response from a student: ```{text}```

Here is a statement: ```{stmt}```

Choose among the following:
- A: The text contains a *direct* paraphrase of the given statement using clearly synonymous wording.
- B: The text does not contain a direct paraphrase of the entire statement, but it contains direct paraphrases of the main parts of the statement.
- C: The text may potentially imply the given statement, but it does not contain a direct paraphrase of the ideas in the statement.

Limit your answer to 100 words, and format your answer in the following python dictionary format:
{
    "Explanation": "[Why the text disqualifies for other options]",
    "Answer": "A"/"B"/"C"
}'''

def get_stmt_dict(args):
    stmt_dict = {}
    attr_dir = os.path.join(COMP_DIR, args.dname)

    fname_lst = [os.path.join(attr_dir, f'{rname}.json') for rname in args.comps]

    for fname in fname_lst:
        comp_name = os.path.basename(fname).split('.json')[0]
        with open(fname) as f:
            stmt_lst = json.load(f)
        stmt_dict[comp_name] = stmt_lst
    return stmt_dict

def get_all_students_to_label(args, out_dir):
    split_fname = os.path.join(DATA_DIR, args.dname, 'splits',
                               f'{args.split_name}.pkl')
    with open(split_fname, 'rb') as f:
        split = pickle.load(f)

    train_sids = split['train'].tolist()
    valid_sids = split['valid'].tolist()
    test_sids = split['test'].tolist()
    sids_list = train_sids + valid_sids + test_sids

    df_fname = os.path.join(DATA_DIR, args.dname, f'df.csv')
    df = pd.read_csv(df_fname)

    student_data = {}
    for sid in sids_list:
        for comp_name in args.comps:
            out_path = os.path.join(out_dir, str(sid), comp_name, 'all_responses.json')
            if not os.path.isfile(out_path):
                break
        else:
            continue # skip if all components have already been processed
        row = df[df.Id == sid].iloc[0]
        item = {'text': row.EssayText}
        student_data[sid] = item

    return student_data

def get_context():
    context = (
        'Your are an expert grader evaluating the semantic structure of a '
        'student response according to a rubric.'
    )
    return context

def get_prompt(args, text, stmt):
    problem_prompt = PROBLEM_PROMPTS[args.dname]
    prompt = (
        FEATURIZER_PROMPT_TEMPLATE
        .replace('{prob}', problem_prompt)
        .replace('{text}', text)
        .replace('{stmt}', stmt)
    )
    return prompt

def load_model(args):
    accelerator = Accelerator()

    if args.model in DEFAULT_MODELS:
        ckpt_path = DEFAULT_MODELS[args.model]
    else:
        ckpt_path = os.path.join(DISTILL_DIR, 'out', args.model, args.ckpt)

    tokenizer = AutoTokenizer.from_pretrained(ckpt_path, add_prefix_space=True, padding_side='left')
    if tokenizer.pad_token is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
        tokenizer.pad_token = tokenizer.eos_token
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type = 'nf4', # information theoretically optimal dtype for normally distributed weights
        bnb_4bit_compute_dtype=torch.float32,
        bnb_4bit_use_double_quant = True, # quantize quantized weights 
        bnb_4bit_quant_storage=torch.float32
    )

    model = AutoModelForCausalLM.from_pretrained(
        ckpt_path,
        quantization_config=quantization_config,
        torch_dtype=torch.float32
    ).eval()
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False
    model.config.pretraining_tp = 1

    return accelerator, model, tokenizer

def generate(args, model, tokenizer, inp_stmt_pairs, pbar):
    conv_list = [[
        {'role': 'system', 'content': get_context()},
        {'role': 'user', 'content': get_prompt(args, inp, stmt)},
    ] for inp, stmt in inp_stmt_pairs]

    distributed_state = PartialState()

    with distributed_state.split_between_processes(conv_list) as split_conv_list:
        inputs_lst = [split_conv_list]
        generated_lst = []
        while len(inputs_lst) > 0:
            conv_list = inputs_lst.pop(0)
            model_inputs = tokenizer.apply_chat_template(
                conv_list,
                padding=True,
                tokenize=True,
                return_dict=True,
                return_tensors='pt',
                add_generation_prompt=True
            )

            try:
                model_inputs = model_inputs.to(distributed_state.device)
                # print(json.dumps(tokenizer.batch_decode(inputs['input_ids'], skip_special_tokens=False), indent=4))
                with torch.no_grad():
                    output = model.generate(
                        **model_inputs,
                        pad_token_id=tokenizer.eos_token_id,
                        max_new_tokens=512,
                        temperature=args.temperature,
                        do_sample=True
                    )
                output = output[:,model_inputs['input_ids'].shape[1]:]
                output_texts = tokenizer.batch_decode(output, skip_special_tokens=True)
                del output
                generated_lst.extend(output_texts)
            except torch.OutOfMemoryError:
                inputs_1 = conv_list[:len(conv_list)//2]
                inputs_2 = conv_list[len(conv_list)//2:]
                tqdm.write(
                    f'Out of memory error. Splitting batch in half...'
                    f'({len(conv_list)} -> ({len(inputs_1)}, {len(inputs_2)}))'
                )
                inputs_lst.append(inputs_1)
                inputs_lst.append(inputs_2)
            finally:
                del model_inputs
                torch.cuda.empty_cache()
                gc.collect()

    all_generated = gather_object(generated_lst)
    return all_generated

def process_batch(model, tokenizer, working_buffer):
    return None

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, required=True)
    parser.add_argument('--dname', type=str, required=True)
    parser.add_argument('--comps', nargs='+', required=True)
    parser.add_argument('--ckpt', type=str, default=None)
    parser.add_argument('--split-name', type=str, default='cv1')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--temperature', type=float, default=1.0)
    parser.add_argument('--out-postfix', type=str, default=None)
    args = parser.parse_args()

    accelerator, model, tokenizer = load_model(args)


    if args.model in DEFAULT_MODELS:
        out_name = f'{args.dname}_{args.model}'
    else:
        out_name = f'{args.dname}_{args.model}-{args.ckpt}'
    if args.out_postfix is not None:
        out_name += f'_{args.out_postfix}'
    out_dir = os.path.join(FEATURIZED_DIR, out_name)

    all_students = get_all_students_to_label(args, out_dir)
    stmt_dict = get_stmt_dict(args)
    flat_stmt_list = [
        (comp_name, stmt)
        for comp_name, stmt_lst in stmt_dict.items()
        for stmt in stmt_lst
    ]

    print(f'Output name: {out_name}')
    print(f'component names: {args.comps}')

    # sid_stmts = list(product(all_students.keys(), flat_stmt_list))
    sid_stmts = []
    for sid in all_students.keys():
        for comp_name, stmt in flat_stmt_list:
            out_path = os.path.join(out_dir, str(sid), comp_name, 'out.json')
            if os.path.isfile(out_path):
                continue
            sid_stmts.append((sid, (comp_name, stmt)))

    # initializes to value 
    sid_comp_remaining_cnt = defaultdict(lambda: dict((k, len(v)) for k, v in stmt_dict.items()))
    response_counter = defaultdict(Counter) # (sid, stmt) --> count
    trial_counter = Counter()
    final_response = defaultdict(dict)
    all_responses = defaultdict(dict)

    def _found_enough_rating(rating_counter):
        found_rating = None
        for rating, cnt in rating_counter.items():
            if cnt == 3:
                found_rating = rating
                break
        return found_rating

    def _save_responses(sid, comp_name):
        dirname = os.path.join(out_dir, str(sid), comp_name)
        if not os.path.isdir(dirname):
            os.makedirs(dirname)

        out_path = os.path.join(dirname, 'out.json')
        with open(out_path, 'w') as f:
            json.dump(final_response[(sid, comp_name)], f, indent=4)
        
        all_responses_path = os.path.join(dirname, 'all_responses.json')
        with open(all_responses_path, 'w') as f:
            json.dump(all_responses[(sid, comp_name)], f, indent=4)

    pbar = tqdm(total=len(sid_stmts), desc=args.dname)
    rounds = 0
    total_to_save = len(all_students) * len(args.comps)
    total_saved = 0
    total_error = 0
    while len(sid_stmts) > 0:
        working_buffer = []
        curr_idx = 0
        rounds += 1

        # add to working buffer until either
        # (1) batch size is reached or
        # (2) all sid stmt pairs have been sweeped
        # remove sid stmt pairs that have been processed
        while len(working_buffer) < args.batch_size*2 and curr_idx < len(sid_stmts):
            sid, (comp_name, stmt) = sid_stmts[curr_idx]

            found_rating = _found_enough_rating(response_counter[(sid, stmt)])
            if found_rating is not None: # found rating with enough count
                sid_stmts = sid_stmts[:curr_idx] + sid_stmts[curr_idx+1:]
                final_response[(sid, comp_name)][stmt] = found_rating
                sid_comp_remaining_cnt[sid][comp_name] -= 1
                pbar.update(1)

                # if all stmts for sid have been processed, save the results
                if sid_comp_remaining_cnt[sid][comp_name] == 0:
                    if accelerator.is_main_process:
                        _save_responses(sid, comp_name)
                    total_saved += 1
            elif trial_counter[(sid, stmt)] >= 9: # max trials reached
                sid_stmts = sid_stmts[:curr_idx] + sid_stmts[curr_idx+1:]
                tqdm.write(f'Max trials reached for sid: {sid}, stmt: {stmt}')
                total_error += 1
                pbar.update(1)
            else: # add and move on to next sid stmt pair
                working_buffer.append((sid, comp_name, stmt))
                curr_idx += 1

        if len(working_buffer) == 0:
            continue

        # generate responses
        inp_stmt_pairs = [
            (all_students[sid]['text'], stmt) for sid, _, stmt in working_buffer
        ]
        start = time.time()
        generated_lst = generate(args, model, tokenizer, inp_stmt_pairs, pbar)
        elapsed = time.time() - start

        for generated, (sid, comp_name, stmt) in zip(generated_lst, working_buffer):
            trial_counter[(sid, stmt)] += 1
            try:
                generated_dict = json.loads(generated)
                rating = generated_dict['Answer']
            except (KeyError, json.JSONDecodeError):
                continue
            generated_dict['text'] = all_students[sid]['text']

            response_counter[(sid, stmt)][rating] += 1
            if stmt not in all_responses[(sid, comp_name)]:
                all_responses[(sid, comp_name)][stmt] = []
            all_responses[(sid, comp_name)][stmt].append(generated_dict)

        pbar.set_postfix({
            'last_elapsed': f'{elapsed:.2f}s',
            'rounds': rounds,
            'total_saved': f'{total_saved}/{total_to_save}',
            'parse_error': total_error
        })

    pbar.close()