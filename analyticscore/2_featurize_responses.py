"""
Response Featurizer (Section 3.2 in the paper)

This script featurizes the student responses into human-understandable feature
values based on the analytic components extracted from the previous step. The
precise meaning of each feature value is described in FEATURIZER_PROMPT_TEMPLATE.
"""

import pandas as pd
import pickle
import os
import re
import json
import random
import numpy as np
import traceback
from glob import glob
import argparse
import multiprocessing as mp
from collections import Counter

from joblib import Parallel, delayed
from tqdm.autonotebook import tqdm
from sklearn.neighbors import NearestNeighbors
from analyticscore.const import DATA_DIR, FEATURIZED_DIR, COMP_DIR
from analyticscore.data.metadata import PROBLEM_PROMPTS
from analyticscore.utils import (
    request, tqdm_joblib, ParseError
)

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
    comp_dir = os.path.join(COMP_DIR, args.dname)

    fname_lst = [os.path.join(comp_dir, f'{rname}.json') for rname in args.components]

    for fname in fname_lst:
        comp_name = os.path.basename(fname).split('.json')[0]
        with open(fname) as f:
            stmt_lst = json.load(f)
        stmt_dict[comp_name] = stmt_lst
    return stmt_dict

def get_all_students_to_label(args):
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
        row = df[df.Id == sid].iloc[0]
        item = {'text': row.EssayText}
        student_data[sid] = item

    return student_data

def get_context(stmt):
    context = (
        'Your are an expert grader evaluating the semantic structure of a '
        'student response according to a rubric.'
    )
    return context

def get_prompt(args, data, stmt):
    problem_prompt = PROBLEM_PROMPTS[args.dname]
    text = data['text']

    prompt = (
        FEATURIZER_PROMPT_TEMPLATE
        .replace('{prob}', problem_prompt)
        .replace('{text}', text)
        .replace('{stmt}', stmt)
    )
    return prompt


def featurize(args, sid, data, stmt_dict):
    out_name = f'{args.dname}_{args.model}_temp{args.temperature}'
    if args.first_n > 1 and args.temperature != 0:
        out_name += f'_first{args.first_n}'
    out_dir=os.path.join(FEATURIZED_DIR, out_name)

    for i, (comp_name, stmts_lst) in enumerate(stmt_dict.items()):
        dirname = os.path.join(out_dir, str(sid), comp_name)
        if not os.path.isdir(dirname):
            os.makedirs(dirname)

        out_path = os.path.join(dirname, 'out.json')
        resp_path = os.path.join(dirname, 'all_responses.json')
        if os.path.isfile(out_path):
            continue

        features = {}
        all_responses = {}
        try:
            for i, stmt in enumerate(stmts_lst):

                context = get_context(stmt)
                prompt = get_prompt(args, data, stmt)

                all_responses[stmt] = []
                answer_counter = Counter()
                # relevance_counter = Counter()

                final_answer = None

                for _ in range(args.first_n * 3 + 2):
                    response_text = request(
                        context=context,
                        prompt=prompt,
                        max_tokens=4096,
                        logdir=dirname,
                        temperature=args.temperature,
                        model=args.model
                    )

                    try:
                        try:
                            response = eval(response_text)
                        except Exception as e:
                            # extract the outermost {}
                            response_text = response_text[response_text.find('{'):response_text.rfind('}')+1]
                            response = eval(response_text)
                        answer = response['Answer']
                        if answer not in ['A', 'B', 'C']:
                            continue
                    except:
                        continue

                    response['text'] = data['text']
                    all_responses[stmt].append(response)
                    # disagree 3 times, abandon the sid

                    answer_counter[answer] += 1

                    answer_count = answer_counter.most_common(1)[0]
                    if answer_count[1] >= args.first_n: # first-to-n decoding
                        final_answer = answer_count[0]
                        break
                else:
                    # used all tries, abandon the entire sid
                    raise ParseError

                # convert idxs to text
                features[stmt] = final_answer
        except Exception:
            traceback.print_exc()
            return None, None
        
        # save them
        if features is not None:
            with open(out_path, 'w') as f:
                json.dump(features, f, indent=4)
        if all_responses is not None:
            with open(resp_path, 'w') as f:
                json.dump(all_responses, f, indent=4)



if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dname', type=str, required=True)
    parser.add_argument('--split-name', type=str, required=True)
    parser.add_argument('--components', nargs='+', required=True)
    parser.add_argument('--num-parallel', type=int, default=40)
    parser.add_argument('--temperature', type=float, default=1)
    parser.add_argument('--first-n', type=int, default=3)
    parser.add_argument('--model', type=str, default='gpt-4.1-mini')
    args = parser.parse_args()

    if (args.temperature == 0) and (args.first_n > 1):
        args.first_n = 1
        print('Using temperature 0, setting first_n to 1')

    all_students = get_all_students_to_label(args)
    stmt_dict = get_stmt_dict(args)

    desc=f'{args.dname} w/ {args.num_parallel} workers'
    with tqdm_joblib(tqdm(desc=desc, total=len(all_students.keys()))) as progress_bar:
        Parallel(n_jobs=args.num_parallel)(
            delayed(featurize)(args, sid, data, stmt_dict) for sid, data in all_students.items()
        )