"""
Preprocess script for items with multi-part responses (ASAP Q7).

This script extracts relevant excerpts from student responses based on the task
description and examples provided in a few-shot learning format.

This script was used only for Q7.
"""

import argparse
import random
import traceback
from tqdm.autonotebook import tqdm
import pandas as pd
import pickle
import os
import re
import json

from analyticscore.const import DATA_DIR, FEWSHOT_DIR, PREPROCESSED_DIR
from analyticscore.utils import request, ParseError

def get_all_students_to_label(dname):
    df_fname = os.path.join(DATA_DIR, dname, 'df.csv')
    df = pd.read_csv(df_fname)

    student_data = {}
    for i, row in df.iterrows():
        sid = str(row.Id)
        item = { 'text': row.EssayText, }
        student_data[sid] = item

    return student_data

def get_fewshot(dname):
    examples_path = os.path.join(DATA_DIR, dname, 'excerpt_examples.json')
    with open(examples_path) as f:
        fewshot = json.load(f)
    return fewshot

def excerpt(args, sid, data, fewshot, dirname, pbar):
    text = data['text']
    feature_list = fewshot['excerpt_description']
    examples = fewshot['examples']

    features = {}
    try:
        for i, feature in enumerate(fewshot['excerpt_description']):
            pbar.set_postfix(
                feature=f'{i+1}/{len(feature_list)}',
                sid=sid
            )

            context = (
                'You are evaluating response texts provided by students '
                'as answers to a problem.'
            )
            prompt = (
                'Extract parts of the response text that specifically '
                f'{feature}. Repeat the relevant parts word by word. '
                f'If no part of the response {feature}, then say '
                '"[NONE]".\n'
                '\n'
                'Here are some examples:\n'
                '\n'
            )

            for item in examples:
                example = item['text']
                extract = item['excerpts'][feature]
                if extract == '':
                    extract = '[NONE]'
                prompt += (
                    f'Response Text: ```{example}```\n'
                    f'Your Answer: {extract}\n'
                    '\n'
                )

            prompt += (
                'Now, here is the text you should analyze:\n'
                f'Response Text: ```{text}```\n'
                f'Your Answer:\n'
                '\n'
                'Format your answer as:\n'
                'Your Answer: [your answer here]'
            )

            for _ in range(5):
                response = request(
                    context=context,
                    prompt=prompt,
                    max_tokens=4096,
                    logdir=dirname,
                    temperature=args.temperature,
                    seed=args.seed,
                    model=args.model
                )

                answer = re.search(r'Your Answer:\s*(.*)$', response)
                if answer is None:
                    continue
                answer = answer.group(1)
                features[f'excerpt_{i}'] = answer
                break
            else:
                raise ParseError

    except Exception:
        traceback.print_exc()
        return None

    excerpt = {
        'excerpt_info': {f'excerpt_{i}': feat
                         for i, feat in enumerate(feature_list)},
        'excerpts': features
    }
    return excerpt

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dname', type=str, required=True)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--model', type=str, default='gpt-4.1')
    args = parser.parse_args()

    out_name = f'excerpt_{args.dname}'
    out_dir = os.path.join(PREPROCESSED_DIR, out_name)

    all_students = get_all_students_to_label(args.dname)
    fewshot = get_fewshot(args.dname)

    keys = list(all_students.keys())
    random.shuffle(keys)
    pbar = tqdm(keys)
    for sid in pbar:
        data = all_students[sid]

        dirname = os.path.join(out_dir, sid)
        if not os.path.isdir(dirname):
            os.makedirs(dirname)

        out_path = os.path.join(dirname, 'out.json')
        if os.path.isfile(out_path):
            continue

        parsed = excerpt(args, sid, data, fewshot, dirname, pbar)

        # save it
        if parsed is not None:
            with open(out_path, 'w') as f:
                json.dump(parsed, f, indent=4)
