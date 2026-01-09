import numpy as np
import backoff
import openai
import os
import torch
import contextlib
import joblib
import json
from copy import deepcopy

import torch
from torch import nn

from tqdm.autonotebook import trange
from openai import OpenAI
# from openai.embeddings_utils import get_embedding
from datetime import datetime

openai.organization = os.getenv("OPENAI_ORG_ID")
openai.api_key = os.getenv("OPENAI_API_KEY")

DEFAULT_GPT_MODEL = "gpt-4o"
EMBEDDING_MODEL = "text-embedding-3-large"
EMBEDDING_ENCODING = "cl100k_base"  # this the encoding for text-embedding-ada-002
MAX_TOKENS = 8000  # the maximum for text-embedding-ada-002 is 8191

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import accuracy_score

OPENAI_CLIENT = OpenAI(max_retries=0)

######## parallel processing ########

@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    """Context manager to patch joblib to report into tqdm progress bar given as argument"""
    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()

# Example custom classifier
class CountClassifier(BaseEstimator, ClassifierMixin):
    def __init__(self, cnt_to_pred):
        super().__init__()
        self.cnt_to_pred = cnt_to_pred
        self.classes_ = np.unique(cnt_to_pred)

    def fit(self, X, y):
        # Implement your fitting logic here
        return self

    def predict(self, X):
        # Implement your prediction logic here
        cnt = X.sum(axis=1)
        pred = np.array([self.cnt_to_pred[min(int(c), len(self.cnt_to_pred)-1)]
                          for c in cnt])
        return pred

    def score(self, X, y):
        # Implement a custom scoring method if needed
        return accuracy_score(y, self.predict(X))


class LogisticCumulativeLink(nn.Module):
    """
    borrowed from https://github.com/EthanRosenthal/spacecutter
    https://github.com/EthanRosenthal/spacecutter/blob/master/spacecutter/models.py

    Converts a single number to the proportional odds of belonging to a class.

    Parameters
    ----------
    num_classes : int
        Number of ordered classes to partition the odds into.
    init_cutpoints : str (default='ordered')
        How to initialize the cutpoints of the model. Valid values are
        - ordered : cutpoints are initialized to halfway between each class.
        - random : cutpoints are initialized with random values.
    """

    def __init__(self, num_classes: int,
                 init_cutpoints: str = 'ordered') -> None:
        assert num_classes > 2, (
            'Only use this model if you have 3 or more classes'
        )
        super().__init__()
        self.num_classes = num_classes
        self.init_cutpoints = init_cutpoints
        if init_cutpoints == 'ordered':
            num_cutpoints = self.num_classes - 1
            cutpoints = torch.arange(num_cutpoints).float() - num_cutpoints / 2
            self.cutpoints = nn.Parameter(cutpoints)
        elif init_cutpoints == 'random':
            cutpoints = torch.rand(self.num_classes - 1).sort()[0]
            self.cutpoints = nn.Parameter(cutpoints)
        else:
            raise ValueError(f'{init_cutpoints} is not a valid init_cutpoints '
                             f'type')

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """
        Equation (11) from
        "On the consistency of ordinal regression methods", Pedregosa et. al.
        """
        sigmoids = torch.sigmoid(self.cutpoints - X)
        link_mat = sigmoids[:, 1:] - sigmoids[:, :-1]
        link_mat = torch.cat((
                sigmoids[:, [0]],
                link_mat,
                (1 - sigmoids[:, [-1]])
            ),
            dim=1
        )
        return link_mat


class OrdinalLogisticModel(nn.Module):
    """
    borrowed from https://github.com/EthanRosenthal/spacecutter
    https://github.com/EthanRosenthal/spacecutter/blob/master/spacecutter/models.py

    "Wrapper" model for outputting proportional odds of ordinal classes.
    Pass in any model that outputs a single prediction value, and this module
    will then pass that model through the LogisticCumulativeLink module.

    Parameters
    ----------
    predictor : nn.Module
        When called, must return a torch.FloatTensor with shape [batch_size, 1]
    init_cutpoints : str (default='ordered')
        How to initialize the cutpoints of the model. Valid values are
        - ordered : cutpoints are initialized to halfway between each class.
        - random : cutpoints are initialized with random values.
    """

    def __init__(self, predictor: nn.Module, num_classes: int,
                 init_cutpoints: str = 'ordered') -> None:
        super().__init__()
        self.num_classes = num_classes
        self.predictor = deepcopy(predictor)
        self.link = LogisticCumulativeLink(self.num_classes,
                                           init_cutpoints=init_cutpoints)

    def forward(self, *args, **kwargs) -> torch.Tensor:
        return self.link(self.predictor(*args, **kwargs))


class ParseError(Exception):
    pass

def load_encoder(model, device=None, show_pbar=True):
    # if model == 'gpt':
    #     def get_text_embs(text_lst):
    #         embs = []
    #         for clause in tqdm(text_lst, disable=not show_pbar):
    #             emb = np.array(get_embedding(clause,
    #                                          engine=EMBEDDING_MODEL))
    #             embs.append(emb)
    #         return np.vstack(embs)
    #     return get_text_embs
    if model == 'sbert':
        from sentence_transformers import SentenceTransformer
        enc = SentenceTransformer('all-MiniLM-L6-v2').to(device).eval()
        return enc.encode
    if model == 'simcse':
        from transformers import AutoModel, AutoTokenizer
        model_name = 'princeton-nlp/sup-simcse-roberta-large'
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        encoder = AutoModel.from_pretrained(model_name).to(device).eval()
        def get_text_embs(text_lst):
            embs_lst = []
            for i in trange((len(text_lst) - 1)//200+1):
                inputs = tokenizer(
                    text_lst[i*200:(i+1)*200], padding=True,
                    truncation=True, return_tensors="pt"
                ).to(device)
                with torch.no_grad():
                    embs = encoder(
                        **inputs, output_hidden_states=True, return_dict=True
                    ).pooler_output.cpu().numpy()
                embs_lst.append(embs)
            return np.vstack(embs_lst)
        return get_text_embs
    else:
        print(model)
        raise NotImplementedError


@backoff.on_exception(
    backoff.expo,
    (
        openai.RateLimitError,
        openai.APIConnectionError,
        openai.InternalServerError
    )
)
@backoff.on_exception(
    backoff.constant,
    openai.APITimeoutError,
    interval=60
)
@backoff.on_exception(
    backoff.constant,
    openai.APIError,
    interval=5
)
def request(
        context=None, prompt=None, logdir=None, logfname='request.log',
        prev_responses=None, join=True, temperature=1, max_tokens=4096,
        model=DEFAULT_GPT_MODEL, seed=None
):
    def _log(text):
        if logdir is not None:
            log_path = os.path.join(logdir, logfname)
            with open(log_path, 'a') as f:
                f.write(text)

    assert prompt is not None
    assert model not in ['gpt3', 'gpt4']
    if model in ['o3', 'o4', 'o3-mini', 'o4-mini']:
        temperature = None
    messages = []
    if context is not None:
        messages.append({
            "role": "system",
            "content": [{
                "type": "input_text",
                "text": context
            }]
        })
        _log(f'>>>[{datetime.now()}] context\n{context}\n')
    messages.append({
        "role": "user",
        "content": [{
            "type": "input_text",
            "text": prompt
        }]
    })
    if prev_responses is not None:
        for resp in prev_responses:
            messages.append({
                "role": "assistant",
                "content": [{
                    "type": "output_text",
                    "text": resp
                }]
            })
    _log(f'>>>[{datetime.now()}] prompt\n')
    _log(json.dumps({
        'temperature': temperature,
        'seed': seed,
        'model': model
    }, indent=4)+'\n')
    _log(f'{prompt}\n')


    responses = []
    input_toks, output_toks = 0, 0
    while True:
        response = OPENAI_CLIENT.responses.create(
            model=model,
            input=messages,
            text={
                "format": {
                    "type": "text"
                }
            },
            temperature=temperature,
            max_output_tokens=max_tokens,
            top_p=1,
        )
        responses.append(response.output_text)
        input_toks += response.usage.input_tokens
        output_toks += response.usage.output_tokens
        if response.status == 'completed':
            break
        elif response.status == 'in_progress':
            raise NotImplementedError
        # responses.append(response["choices"][0]["message"]["content"])
        # if response["choices"][0]["finish_reason"] == "stop":
        #     break
        # messages.append(response["choices"][0]["message"])
    _log(f'>>>[{datetime.now()}] input tokens: {input_toks}\n')
    _log(f'>>>[{datetime.now()}] output tokens: {output_toks}\n')
    _log(f'>>>[{datetime.now()}] response\n{"".join(responses)}\n\n')
    if join:
        responses = "".join(responses).strip()
    return responses
