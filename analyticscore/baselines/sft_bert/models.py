import os
import torch
import torch.nn as nn

import transformers
from transformers import AutoTokenizer, AutoModel, AutoModelForSequenceClassification as AutoClassifier

transformers.logging.set_verbosity_error()


class TransformerModel(nn.Module):
    def __init__(self, llm, num_labels,
                 hidden_dim=32,
                 dropout_prob=0.1):
        super(TransformerModel, self).__init__()
        self._args = {k: v for k, v in locals().items() if k != 'self'}
        self.tokenizer = AutoTokenizer.from_pretrained(llm)
        # self.model = AutoClassifier.from_pretrained(
        self.model = AutoModel.from_pretrained(
            llm, num_labels=num_labels
        )
        self.device = 'cpu'

        # classification head
        input_dim = self.model.config.hidden_size

        self.classifier = nn.Sequential(
            nn.Dropout(dropout_prob),
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_dim, num_labels)
        )

    def forward(self, batch):
        input_texts = batch['text']
        inputs = self.tokenizer(input_texts, return_tensors="pt", padding=True, truncation=True)
        inputs = inputs.to(self.device)
        cls_inp = self.model(**inputs)
        # outputs = cls_inp.logits
        cls_inp = cls_inp.last_hidden_state[:,0]

        outputs = self.classifier(cls_inp)

        return outputs

    def to(self, device):
        super().to(device)
        self.device = device
        return self

    def save(self, save_dir, name):
        ckpt_path = os.path.join(save_dir, f'{name}.ckpt')
        torch.save({
            'state_dict': self.state_dict(),
            'args': self._args        
        }, ckpt_path)

    def load(self, save_dir, name):
        ckpt_path = os.path.join(save_dir, f'{name}.ckpt')
        ckpt = torch.load(ckpt_path)
        self.load_state_dict(ckpt['state_dict'])
