"""
Analytic Component Extractor (Section 3.1 in the paper)

This script extracts analytic components from student responses to a task, 
which are explicitly identifiable statements or claims made in the responses.
"""

import json
import os
import re
import sys
import pandas as pd
import pickle
import argparse

from utils import request
from data.metadata import PROBLEM_STMTS
from analyticscore.const import DATA_DIR, COMP_DIR

CONTEXT=(
    'You are an expert assessment specialist that analyzes the various '
    'statements and claims made in student responses to a question.\n'
    '\n'
    'Format your answer in the following python list format:\n'
    '[\n'
    '\t"Statement/claim #1",\n'
    '\t"Statement/claim #2",\n'
    '\t...\n'
    ']'
)

def get_prompt(
        problem, fewshot_df, excerpts=None, 
        excerpt_id=None, n_comps=10, existing_stmts=[]
):
    from_excerpts = (excerpts is not None and excerpt_id is not None)
    prompt = (
        f'Students were asked the following question:\n'
        '```\n'
        f'{problem}\n'
        '```\n'
        '\n'
        f'Here are several examples of {"parts of" if from_excerpts else ""} '
        'student responses to the question'
    )

    if from_excerpts:
        prompt += (
            'These are the parts of the response where the student:\n'
            f'\t- {excerpts["excerpt_info"][excerpt_id]}.:\n\n'
        )
        for i, row in fewshot_df.iterrows():
            sid = row.Id
            response = excerpts['excerpts'][sid][excerpt_id]
            prompt += f'Part of Student Response: {response}\n'
            prompt += '\n'
    
        prompt += (
            '\n'
            'As a reminder, these were the parts of the response where the '
            'student:\n'
            f'\t- {excerpts["excerpt_info"][excerpt_id]}.\n'
        )
    else:
        prompt += ':\n\n'
        for i, row in fewshot_df.iterrows():
            sid = row.Id
            response = row['text']
            prompt += f'Student Response: {response}\n'
            prompt += '\n'

    prompt += (
        '\n'
        f'Please tell me {n_comps} short, simple, and representative '
        'statement, claims, or arguments that are common across many student '
        'responses and that distinguish these student responses from others. '
        'Each of these "features" should identify an actual statement or claim '
        'made in the student responses, not a general description of it.\n'
    )
    if len(existing_stmts) != 0:
        stmt_string = '\n'.join([f'\t"{stmt}"' for stmt in existing_stmts])
        prompt += (
            '\n'
            'Here are some statements/claims that you have '
            'already identified from the student responses:\n'
            f'{stmt_string}\n'
            'Find a more diverse set of additional statements/claims from '
            'the student responses above that cover a much broader range of '
            'ideas. The new statements/claims you find should not have '
            'overlapping meaning with the above.\n'
        )

    prompt += (
        '\n'
        'When identifying statements or claims, adhere to the following '
        'guidelines:\n'
        ' - Use the specific wording mentioned in the student response when '
        'it is crucial to distinguishing between responses.\n'
        ' - Ensure that each statement or claim is **atomic and isolated**. '
        'This means that the statements and claims should **not combine** '
        'multiple ideas, contexts, or supporting details. For example, instead of:\n'
        '    * "[Statement A], because [Statement B]", or\n'
        '    * "[Statement A], and [Statement B]", or\n'
        '    * "[Statement A], so [Statement B]" etc.,\n'
        '"[Statement A]" and "[Statement B]" should be listed separately.'
    )

    return prompt


def parse_comp_from_response(text, scale_range, excerpt_id=None):
    comp_pattern = re.compile(r'\d+\.\s\**(?P<attribute_description>[^\*]+)\**,?')
    scale_pattern = re.compile(r'^-\s\**(?P<scale_name>[^\*]+)\**:\s(?P<description>.*)$')
    example_pattern = re.compile(r'^--\s\**Example\**:\s"(?P<example>.*)",?$')

    data = []
    current_item = {}
    current_scale = None

    for line in text.split('\n'):
        line = line.strip()

        comp_match = comp_pattern.match(line)
        if comp_match:
            if len(current_item) != 0:
                data.append(current_item)
            comp_desc = comp_match.group('attribute_description').strip()
            current_item = {'attribute_description': comp_desc, 'scale': {}}
            if excerpt_id is not None:
                current_item['excerpt_id'] = excerpt_id
            continue

        scale_match = scale_pattern.match(line)
        if scale_match:
            current_scale = scale_match.group('scale_name')
            current_item['scale'][current_scale] = {
                'description': scale_match.group('description').strip(),
                'example': ''
            }
            continue

        example_match = example_pattern.match(line)
        if example_match:
            example_str = example_match.group('example').strip()
            current_item['scale'][current_scale]['example'] = example_str

    if len(current_item) != 0:
        data.append(current_item)

    out = {'scale': scale_range, 'attr': data}
    return out

def load_excerpt(excerpt_dir, sid_splits):
    if excerpt_dir is None:
        return None
    excerpt = {'excerpt_info': None, 'excerpts': {}}
    for sid in sid_splits['train']:
        fname = os.path.join(excerpt_dir, str(sid), 'out.json')
        with open(fname, 'r') as f:
            data = json.load(f)
        if excerpt['excerpt_info'] is None:
            excerpt['excerpt_info'] = data['excerpt_info']
        for key in excerpt:
            excerpt['excerpts'][sid] = data['excerpts']
    return excerpt

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dname', type=str, required=True)
    parser.add_argument('--split-name', type=str, default='cv1')
    parser.add_argument('--show-prompt-only', action='store_true')
    parser.add_argument('--n-rounds', type=int, default=2)
    parser.add_argument('--comps-per-round', type=int, default=15)
    parser.add_argument('--temperature', type=float, default=0.2)
    parser.add_argument('--model', type=str, default='gpt-4.1')
    parser.add_argument('--comp-prefix', type=str, default='comp')
    parser.add_argument('--n-fewshot', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--excerpt-dir', type=str, default=None)
    args = parser.parse_args()

    out_dir = os.path.join(COMP_DIR, args.dname)
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)

    if os.path.isfile(os.path.join(out_dir, f'{args.comp_prefix}_0.json')):
        print('component already exists')
        sys.exit(0)

    problem = PROBLEM_STMTS[args.dname]

    # determine score threshold schedule 
    if args.n_rounds == 1:
        if args.dname == 'asap_07':
            raise NotImplementedError
    elif args.n_rounds == 2:
        excerpt_id_round = ['excerpt_0', 'excerpt_1']
    else:
        raise NotImplementedError

    df = pd.read_csv(os.path.join(DATA_DIR, args.dname, 'df.csv'))
    split_fname = os.path.join(
        DATA_DIR, args.dname, 'splits', f'{args.split_name}.pkl'
    )
    with open(split_fname, 'rb') as f:
        sid_splits = pickle.load(f)

    excerpts = load_excerpt(args.excerpt_dir, sid_splits)

    train_df = df[df.Id.isin(sid_splits['train'])]

    # sample a subset of labeled data
    sampled_df = train_df.sample(n=args.n_fewshot, random_state=args.seed)
        
    comps = []
    if excerpts is None:
        for round in range(args.n_rounds):
            fewshot_df = sampled_df
            fewshot_df['text'] = fewshot_df['EssayText']

            prompt = get_prompt(
                problem,
                fewshot_df,
                n_comps=args.comps_per_round,
                existing_stmts=comps
            )

            if args.show_prompt_only:
                print(prompt)
                continue

            resp = request(context=CONTEXT,
                           prompt=prompt,
                           logdir=out_dir,
                           logfname=f'{args.comp_prefix}.log',
                           temperature=args.temperature,
                           model=args.model,
                           seed=args.seed)
            comp = eval(resp)
            comps.append(comp)
    else:
        assert (args.dname == 'asap_07'), (
            'Threshold to excerpt_id mapping is specific to asap_07'
        )
        # this layering scheme is specific to asap_07
        for round in range(args.n_rounds):
            excerpt_id = excerpt_id_round[round]
            fewshot_df = sampled_df
            fewshot_df['text'] = fewshot_df['EssayText']

            prompt = get_prompt(
                problem,
                fewshot_df,
                excerpts=excerpts,
                excerpt_id=excerpt_id,
                n_comps=15, 
                existing_stmts=comps,
            )

            if args.show_prompt_only:
                print(prompt)
                continue

            resp = request(context=CONTEXT,
                           prompt=prompt,
                           logdir=out_dir,
                           logfname=f'{args.comp_prefix}.log',
                           temperature=args.temperature,
                           model=args.model,
                           seed=args.seed)
            comp = eval(resp)
            comps.append(comp)

    if args.show_prompt_only:
        sys.exit(0)

    for i, comp in enumerate(comps):
        path = os.path.join(out_dir, f'{args.comp_prefix}_{i}.json')
        with open(path, 'w') as f:
            json.dump(comp, f, indent=4)
