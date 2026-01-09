"""
Generating training data for distilling the featurizer (Section 3.2 in the paper)

This script generates training data to be used for distilling the featurizer. 
It randomly samples the (response, component) pairs across all items, where 
response is a student response from the training set, and component is an
analytic component extracted earlier. The script then prompts the LLM to
perform the featurization task on the sampled pairs, and saves the prompts and 
results in a structured format.
"""

import pandas as pd
import pickle
import os
import re
import json
import random
from glob import glob
import argparse
from collections import Counter
import shutil
from joblib import Parallel, delayed
from tqdm.autonotebook import tqdm

from analyticscore.const import ROOT_DIR, DATA_DIR, COMP_DIR, DISTILL_DIR
from analyticscore.data.metadata import PROBLEM_PROMPTS
from analyticscore.utils import (
    request, tqdm_joblib, ParseError
)

PROMPT_TEMPLATE = '''Students were asked the following question: ```{prob}```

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

with open(os.path.join(ROOT_DIR, 'component_config.json')) as f:
    COMPONENT_CONFIG = json.load(f)

def get_distillation_data(args):
    dirname = os.path.join(DISTILL_DIR, 'data', args.data_name)
    if not os.path.isdir(dirname):
        os.makedirs(dirname)

    out_path = os.path.join(dirname, f'samples.json')
    if os.path.isfile(out_path):
        with open(out_path) as f:
            data = json.load(f)
            return data
        
    seed_tuples_set = set()
    seed_data = []
    if args.seed_data_name is not None:
        seed_data_dir = os.path.join(DISTILL_DIR, 'data', args.seed_data_name)
        seed_data_path = os.path.join(seed_data_dir, f'samples.json')
        if not os.path.isfile(seed_data_path):
            raise ValueError(f'No such file: {seed_data_path}')
        with open(seed_data_path) as f:
            seed_data = json.load(f)
        for sample in seed_data:
            seed_tuples_set.add((sample['dname'], sample['sid'], sample['stmt']))
        for sample in seed_data:
            # copy directory into new directory
            from_dir = os.path.join(seed_data_dir, f'{sample["idx"]:05d}')
            to_dir = os.path.join(dirname, f'{sample["idx"]:05d}')
            if not os.path.isdir(to_dir):
                shutil.copytree(from_dir, to_dir)

        print(f'Found {len(seed_data)} seed samples.')
        print(f'sampling {args.num_samples - len(seed_data)} samples from the rest of the data.')


    print('choosing samples to label for distillation...')    
    data = list()

    for dnum in range(1, 11):
        dname = f'asap_{dnum:02d}'
        comp_list = COMPONENT_CONFIG[dname]
        df_path = os.path.join(DATA_DIR, dname, 'df.csv')
        df = pd.read_csv(df_path)

        split_fname = os.path.join(DATA_DIR, dname, 'splits', f'{args.split_name}.pkl')

        with open(split_fname, 'rb') as f:
            sid_splits = pickle.load(f)

        pbar = tqdm(sid_splits['train'], desc=dname, leave=False)
        for sid in pbar:
            text = df[df.Id == sid].iloc[0].EssayText
            for comp_name in comp_list:
                comp_path = os.path.join(COMP_DIR, dname, f'{comp_name}.json')
                with open(comp_path) as f:
                    stmt_list = json.load(f)
                for stmt in stmt_list:
                    if (dname, int(sid), stmt) in seed_tuples_set:
                        continue
                    data.append({
                        'dname': dname,
                        'sid': int(sid),
                        'text': text,
                        'stmt': stmt
                    })

    # fix random seed & subsample
    random.seed(args.seed)
    sampled_data = random.sample(data, args.num_samples - len(seed_tuples_set))
    # add idx
    for idx, item in enumerate(sampled_data):
        item['idx'] = idx + len(seed_tuples_set)

    # save sampled data    
    with open(out_path, 'w') as f:
        json.dump(seed_data + sampled_data, f, indent=4)
    return sampled_data

def get_prompt(data):
    text = data['text']
    stmt = data['stmt']
    dname = data['dname']

    problem_prompt = PROBLEM_PROMPTS[dname]
    prompt = (
        PROMPT_TEMPLATE
        .replace('{prob}', problem_prompt)
        .replace('{text}', text)
        .replace('{stmt}', stmt)
    )
    return prompt

def featurize(args, data):
    idx = data['idx']
    out_dirname = os.path.join(DISTILL_DIR, 'data', args.data_name, f'{idx:05d}')
    if os.path.isfile(os.path.join(out_dirname, 'out.json')):
        return
    if not os.path.isdir(out_dirname):
        os.makedirs(out_dirname)
    all_responses = []
    context = (
        'Your are an expert grader evaluating the semantic structure of a '
        'student response according to a rubric.'
    )
    prompt = get_prompt(data)
    answer_counter = Counter()
    majority_answer = None

    for _ in range(9):
        response_text = request(
            context=context,
            prompt=prompt,
            max_tokens=4096,
            logdir=out_dirname,
            temperature=args.temperature,
            model=args.model
        )

        try:
            try:
                response = eval(response_text)
            except Exception as e:
                response_text = response_text[response_text.find('{'):response_text.rfind('}')+1]
                response = eval(response_text)
            answer = response['Answer']
            if answer not in ['A', 'B', 'C']:
                continue
        except Exception as e:
            continue
        
        item = {}
        item['output'] = response
        item['context'] = context
        item['prompt'] = prompt
        item['sid'] = data['sid']
        item['text'] = data['text']
        item['dname'] = data['dname']
        all_responses.append(item)
        answer_counter[answer] += 1

        curr_majority = answer_counter.most_common(1)[0]
        if curr_majority[1] >= 3:   # first-to-three decoding
            majority_answer = curr_majority[0]
            break
    else:
        print('Parse Error:')
        print(f'idx: {idx}')
        print(f'dname: {data["dname"]}')
        print(f'sid: {data["sid"]}')
        print(f'stmt: {data["stmt"]}')
        return
    
    majority_responses = [item for item in all_responses 
                          if item['output']['Answer'] == majority_answer]
    
    with open(os.path.join(out_dirname, 'all_responses.json'), 'w') as f:
        json.dump(all_responses, f, indent=4)
    with open(os.path.join(out_dirname, 'out.json'), 'w') as f:
        json.dump(majority_responses, f, indent=4)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-name', type=str, required=True)
    parser.add_argument('--seed-data-name', type=str, default=None, 
                        help='if provided, will include the seed data in the new dataset')
    parser.add_argument('--num-samples', type=int, default=2000)
    parser.add_argument('--num-parallel', type=int, default=40)
    parser.add_argument('--split-name', type=str, default='cv1')
    parser.add_argument('--temperature', type=float, default=1)
    parser.add_argument('--model', type=str, default='gpt-4.1')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    sampled_data = get_distillation_data(args)

    with tqdm_joblib(tqdm(desc='Featurizing', total=len(sampled_data))) as progress_bar:
        Parallel(n_jobs=args.num_parallel)(delayed(featurize)(args, data) for data in sampled_data)
