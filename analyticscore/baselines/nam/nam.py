import os
import json
import pickle
import torch
import numpy as np
import pandas as pd
from tqdm import tqdm
from sklearn.metrics.pairwise import cosine_similarity
from nltk.util import ngrams
from sentence_transformers import SentenceTransformer

from analyticscore.const import COMP_DIR, DATA_DIR

CURR_DIR=os.path.dirname(os.path.abspath(__file__))

def get_stmt_dict(args):
    stmt_dict = {}
    attr_dir = os.path.join(COMP_DIR, args.dname)

    fname_lst = [os.path.join(attr_dir, f'{rname}.json') for rname in args.attr_names]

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

def ngram_tokenizer(text, args):
    min_n = args.min_n
    max_n = args.max_n

    tokens = text.split()
    ngrams_list = []
    for n in range(min_n, max_n + 1):
        ngrams_list.extend(ngrams(tokens, n))

    return ngrams_list

def featurize(args, sid, data, stmt_dict, encoder):
    out_dir = os.path.join(CURR_DIR, 'outputs', args.out_name, str(sid))
    os.makedirs(out_dir, exist_ok=True)

    # calculate the BERT embeddings for all n-grams
    ngrams_list = ngram_tokenizer(data['text'], args)
    if not ngrams_list:
        tqdm.write(f'No n-grams found for sid: {sid}')
        for attr_name in stmt_dict.keys():
            out_path = os.path.join(out_dir, f'{attr_name}.json')
            with open(out_path, 'w') as f:
                # values are 0
                json.dump({stmt: 0.0 for stmt in stmt_dict[attr_name]}, f, indent=4)
        return

    processed_ngrams = [' '.join(ngram) for ngram in ngrams_list]
    ngram_embeddings = encoder.encode(processed_ngrams)


    for attr_name, stmt_lst in stmt_dict.items():
        out_path = os.path.join(out_dir, f'{attr_name}.json')
        stmt_embeddings = encoder.encode(stmt_lst)

        # Calculate cosine similarity between n-gram embeddings and statement embeddings
        cos_sim_matrix = cosine_similarity(ngram_embeddings, stmt_embeddings)

        # Get the maximum cosine similarity for each stmt
        max_cos_sim = np.max(cos_sim_matrix, axis=0)

        # store the results in a dictionary of stmt: cosine similarity
        result = {stmt: float(sim) for stmt, sim in zip(stmt_lst, max_cos_sim)}

        with open(out_path, 'w') as f:
            json.dump(result, f, indent=4)

if __name__=='__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--dname', type=str, required=True)
    parser.add_argument('--split-name', type=str, required=True)
    parser.add_argument('--attr-names', nargs='+', required=True)
    parser.add_argument('--min_n', type=int, default=2, help='Minimum n for n-grams')
    parser.add_argument('--max_n', type=int, default=10, help='Maximum n for n-grams')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()

    args.out_name = f'{args.dname}_max{args.max_n}_min{args.min_n}'

    encoder = SentenceTransformer('all-MiniLM-L6-v2').to(args.device).eval()

    # Example usage
    stmt_dict = get_stmt_dict(args)
    all_students = get_all_students_to_label(args)
    for sid, data in tqdm(all_students.items()):
        featurize(args, sid, data, stmt_dict, encoder)