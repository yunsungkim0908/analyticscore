import pandas as pd
import numpy as np
import os
import json
import random
import argparse
import pickle
from tqdm import tqdm
from collections import Counter

from joblib import Parallel, delayed
from sklearn.metrics.pairwise import cosine_similarity
# from openai.embeddings_utils import get_embedding
from analyticscore.const import DATA_DIR
from analyticscore.utils import request, EMBEDDING_MODEL, tqdm_joblib
from sentence_transformers import SentenceTransformer

OUT_DIR = os.path.join(os.path.dirname(__file__), 'out')

os.environ["TOKENIZERS_PARALLELISM"] = "false"

ANSWER_TEMPLATE = '''{
    "Explanation": "[Reasoning behind scoring]",
    "Score received": [numerical score]
}
'''

def get_metadata(dname):
    problem_path = os.path.join(DATA_DIR, 'metadata', 'problems', f'{dname}.txt')
    rubric_path = os.path.join(DATA_DIR, 'metadata', 'rubric', f'{dname}.txt')
    metadata = {}
    with open(problem_path) as f:
        metadata['problem'] = f.read()
    with open(rubric_path) as f:
        metadata['rubric'] = f.read()
    return metadata

def get_embeddings_by_score(args, df, train_sids):
    if args.emb_model == 'random':
        return None
    
    path = os.path.join(DATA_DIR, args.dname, f'emb_{args.emb_model}.pkl')
    if os.path.exists(path):
        with open(path, 'rb') as f:
            emb = pickle.load(f)
    else:
        emb = {}

    missing_sids = set(df.Id.tolist()) - set(emb.keys())
    if len(missing_sids) > 0:
        if args.emb_model == 'sbert':
            enc = SentenceTransformer('all-MiniLM-L6-v2').to(args.device).eval()
            # texts is text for each sid in missing_sids
            texts = [df[df.Id==sid].EssayText.iloc[0] for sid in missing_sids]
            emb = enc.encode(texts)
            emb = {sid: emb[i] for i, sid in enumerate(missing_sids)}
            with open(path, 'wb') as f:
                pickle.dump(emb, f)
        elif args.emb_model == 'gpt':
            raise NotImplementedError
            # pbar = tqdm(missing_sids)
            # try:
            #     for sid in pbar:
            #         text = df[df.Id==sid].EssayText.iloc[0]
            #         emb[sid] = get_embedding(text, engine=EMBEDDING_MODEL)
            # except Exception as e:
            #     print(e)
            # finally:
            #     with open(path, 'wb') as f:
            #         pickle.dump(emb, f)
        else:
            raise ValueError(f'Unknown embedding model: {args.emb_model}')
    
    sids_array = np.array(list(emb.keys()))
    emb_mat = np.array(list(emb.values()))
    # store embeddings by score
    emb_by_score = {}
    for score in df.Score1.unique():
        mask = np.array([((sid in train_sids) & (df[df.Id == sid].Score1.iloc[0] == score)) 
                         for sid in sids_array])
        (df.Score1 == score) & df.Id.isin(train_sids)
        emb_by_score[score] = {
            'sid': sids_array[mask],
            'emb_mat': emb_mat[mask]
        }
    test_mask = np.array([sid not in train_sids for sid in sids_array])
    emb_by_score['test'] = {
        'sid': sids_array[test_mask],
        'emb_mat': emb_mat[test_mask]
    }
    
    return emb_by_score

def get_fewshot_examples(args, df, train_sids, sid, embs_by_score):
    if embs_by_score is None:
        train_df = df[df.Id.isin(train_sids)]
        example_df = train_df.groupby('Score1').apply(
            lambda x: x.sample(args.n_fewshot), include_groups=False
        ).reset_index(drop=True)
        example_sids = example_df.Id.tolist()
    else:
        raise NotImplementedError
        # test_embs = embs_by_score['test']
        # # find the index of sid in test_emb
        # sid_idx = np.where(test_embs['sid'] == sid)[0][0]

        # query_vector = test_embs['emb_mat'][sid_idx].reshape(1, -1)

        # example_sids = np.array([])
        # candidate_sids = np.array([])
        # candidate_sims = np.array([])
        # n_per_score = args.n_fewshot // len(df.Score1.unique())
        # n_surplus = args.n_fewshot % len(df.Score1.unique())
        # for score in df.Score1.unique():
        #     emb = embs_by_score[score]
        #     sids_array = emb['sid']
        #     emb_mat = emb['emb_mat']
            
        #     sim = cosine_similarity(query_vector, emb_mat).flatten()
        #     top_idxs = np.argsort(sim)[::-1][:n_per_score + n_surplus]
        #     example_sids = np.concatenate([example_sids, sids_array[top_idxs[:n_per_score]]])
        #     candidate_sids = np.concatenate([candidate_sids, sids_array[top_idxs[n_per_score:]]])
        #     candidate_sims = np.concatenate([candidate_sims, sim[top_idxs[n_per_score:]]])
        # # choose the top candidate sids
        # top_idxs = np.argsort(candidate_sims)[::-1][:n_surplus]
        # example_sids = np.concatenate([example_sids, candidate_sids[top_idxs]])

    example_sids = list(example_sids)
    random.shuffle(example_sids)
    examples = []
    for sid in example_sids:
        text_i = df[df.Id == sid].EssayText.iloc[0]
        score = df[df.Id == sid].Score1.iloc[0]
        examples.append({
            'text': text_i,
            'score': score
        })  
    return examples

def get_context(dname):
    context = 'You are an expert grader who is grading student responses to an assignment according to a rubric.'
    return context

def get_prompt(text, examples, metadata, max_score):
    problem = metadata['problem']
    rubric = metadata['rubric']
    prompt = (
        'Students were asked the following question:\n'
        f'{problem}\n'
        '\n'
        'The rubric for grading the student responses is as follows:\n'
        f'{rubric}\n'
        '\n'
        'Following are some examples of student responses to the question and the score they received according to the rubric:\n'
        '\n'
    )
    for example in examples:
        prompt += (
            f'Student response: {example["text"]}\n'
            f'Score received: {example["score"]}\n\n'
        )
    prompt += (
        f'Please provide a score for the following student response from a scale of 1-{max_score}:\n\n'
        f'Student response: {text}\n'
        '\n'
        'Give your response in the following python dictionary format:\n'
    )
    prompt += ANSWER_TEMPLATE

    return prompt

def grade(args, df, sid, embs_by_score, metadata):
    out_name = f'gpt_{args.emb_model}_{args.n_fewshot}-shot'
    out_dir = os.path.join(OUT_DIR, out_name, args.dname, str(sid))
    out_path = os.path.join(out_dir, 'out.json')
    if os.path.isfile(out_path):
        return
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    max_score = df.Score1.max()
    text = df[df.Id == sid].EssayText.iloc[0]

    score_cnt = Counter()
    result = {'responses': [], 'final_score': None}
    for _ in range(9):
        examples = get_fewshot_examples(args, df, train_sids, sid, embs_by_score)
        prompt = get_prompt(text, examples, metadata, max_score)
        context = get_context(args.dname)

        response = request(context=context, prompt=prompt, logdir=out_dir,
                        temperature=args.temperature, model=args.model)
        try:
            response = response[response.find('{'):response.rfind('}')+1]
            response = json.loads(response)
            # response = eval(response)
        except (json.JSONDecodeError, IndexError):
            continue
        result['responses'].append(response)
        score = response['Score received']
        score_cnt[score] += 1
        if score_cnt[score] >= 3:
            result['final_score'] = score
            break
    else:
        tqdm.write('Parse Error')
        tqdm.write(f'sid: {sid}')
        return

    with open(out_path, 'w') as f:
        json.dump(result, f, indent=4)

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dname', type=str, required=True)
    parser.add_argument('--split-name', type=str, required=True)
    parser.add_argument('--n-fewshot', type=int, default=20)
    parser.add_argument('--n-parallel', type=int, default=40)
    parser.add_argument('--temperature', type=float, default=0.7)
    parser.add_argument('--model', type=str, default='gpt-4.1')
    parser.add_argument('--emb-model', type=str, default='random')
    parser.add_argument('--device', type=str, default='cuda:0')
    args = parser.parse_args()

    print(f'{args.dname} {args.split_name} {args.n_fewshot}-shot, emb: {args.emb_model}')
    print('loading data...')
    split_fname = os.path.join(DATA_DIR, args.dname, 'splits',
                               f'{args.split_name}.pkl')
    with open(split_fname, 'rb') as f:
        split = pickle.load(f)
    train_sids = split['train'].tolist() + split['valid'].tolist()
    test_sids = split['test'].tolist()

    metadata = get_metadata(args.dname)

    df_fname = os.path.join(DATA_DIR, args.dname, f'df.csv')
    df = pd.read_csv(df_fname)
    print('load done.')

    print('getting embeddings...')
    embs_by_score = get_embeddings_by_score(args, df, train_sids)
    print('emb done.')

    # test_sids = test_sids[:1]
    with tqdm_joblib(tqdm(total=len(test_sids))) as pbar:
        Parallel(n_jobs=args.n_fewshot)(delayed(grade)(args, df, sid, embs_by_score, metadata) for sid in test_sids)
