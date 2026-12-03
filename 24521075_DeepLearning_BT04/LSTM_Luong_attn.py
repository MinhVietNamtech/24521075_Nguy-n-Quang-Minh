import torch
import torch.nn as nn
import math
from typing import Tuple

from vocab import Vocab

def DotProductAttention(q, k, v, mask=None):
    scores = torch.bmm(q, k.transpose(1,2)) / math.sqrt(q.shape[-1])
    attn_weights = nn.functional.softmax(scores, dim=-1)
    context = torch.bmm(attn_weights, v).squeeze(dim=-2) # (bs, dim)
    return context, attn_weights

class Seq2seqLSTM(nn.Module):
    def __init__(self,
                 d_model: int,
                 n_encoder: int,
                 n_decoder: int,
                 dropout: int,
                 vocab: Vocab):
        super(Seq2seqLSTM, self).__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.n_encoder = n_encoder
        self.n_decoder = n_decoder
        self.dropout = dropout

        self.src_embedding = nn.Embedding(
            num_embeddings=vocab.total_src_tokens,
            embedding_dim=d_model,
            padding_idx = vocab.pad_idx
        )

        self.encoder = nn.LSTM(
            input_size=d_model,
            hidden_size = d_model,
            num_layers=n_encoder,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        self.tgt_embedding = nn.Embedding(
            num_embeddings=vocab.total_tgt_tokens,
            embedding_dim=2*d_model,
            padding_idx = vocab.pad_idx
        )

        self.decoder = nn.LSTM(
            input_size=2*d_model,
            hidden_size=2*d_model,
            num_layers=n_decoder,
            batch_first=True,
            bidirectional=False,
            dropout=dropout
        )

        self.attention = DotProductAttention
        self.output_head = nn.Linear(2*d_model, vocab.total_tgt_tokens)
        self.loss_function = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def forward(self, x, y):
        embedded_x = self.src_embedding(x)
        bs, l, dim = embedded_x.shape

        hidden_states = []
        for ith in range(l):
            _, (h, c) = self.encoder(embedded_x[:, ith].unsqueeze(1))
            h = h.reshape(self.n_encoder, 2, bs, -1)
            h = h.permute(0,2,1,-1).reshape(self.n_encoder, bs, 1, -1)
            hidden_states.append(h)

        enc_hidden_states = torch.cat(hidden_states, dim=2)
        enc_hidden_states = enc_hidden_states[:self.n_decoder]

        _,tgt_len = y.shape
        logits = []
        dec_hidden_state = torch.zeros((self.n_decoder, bs, 2*dim)).to(device=x.device)
        for ith in range(tgt_len-1):
            y_ith = y[:, ith].unsqueeze(-1)
            dec_hidden_state = self.forward_step(y_ith, enc_hidden_states, dec_hidden_state)
            last_hidden_state = dec_hidden_state[-1]
            logit = self.output_head(last_hidden_state)
            logits.append(logit)

        logits = torch.stack(logits, dim=1)
        loss = self.loss_function(logits.reshape(-1, self.vocab.total_tgt_tokens), y[:, 1:].reshape(-1,))
        return loss

    def aligning(self, q, k, v, mask=None):
        contexts= []
        for layer in range(self.n_decoder):
            # Layer-level
            q_ith = q[layer]
            k_ith = k[layer]
            v_ith = v[layer]

            q_ith = q_ith.unsqueeze(1)
            context,_ = self.attention(q_ith, k_ith, v_ith, mask)
            contexts.append(context)
        contexts = torch.stack(contexts, dim=0)
        return contexts

    def forward_step(self, y, enc_hidden_states, dec_hidden_state):
        embedded_y = self.tgt_embedding(y)
        cell_mem = self.aligning(dec_hidden_state, enc_hidden_states, enc_hidden_states)
        _, (dec_hidden_state, _) = self.decoder(embedded_y, (dec_hidden_state, cell_mem))
        return dec_hidden_state.contiguous()

    def predict(self, x):
        self.eval()
        embedded_x = self.src_embedding(x)
        bs, l, dim = embedded_x.shape

        hidden_states = []
        for ith in range(l):
            _, (h, c) = self.encoder(embedded_x[:, ith].unsqueeze(1))
            h = h.reshape(self.n_encoder, 2, bs, -1)
            h = h.permute(0,2,1,-1).reshape(self.n_encoder, bs, 1, -1)
            hidden_states.append(h)

        enc_hidden_states = torch.cat(hidden_states, dim=2)
        enc_hidden_states = enc_hidden_states[:self.n_decoder]
        y_ith = torch.zeros(bs, 1).fill_(self.vocab.bos_idx).long().to(x.device) # (bs, 1)
        mark_eos = torch.zeros_like(y_ith).bool()
        dec_hidden_state = torch.zeros((self.n_decoder, bs, 2*dim)).to(x.device)
        outputs = []

        while True:
            dec_hidden_state = self.forward_step(y_ith, enc_hidden_states, dec_hidden_state)
            # get the last hidden states
            last_hidden_states = dec_hidden_state[-1] # (bs, dim)
            logit = self.output_head(last_hidden_states)
            
            y_ith = logit.argmax(dim=-1, keepdim=True) # (bs, 1)
            outputs.append(y_ith)
            mark_eos |= (y_ith == self.vocab.eos_idx)
            
            if all(mark_eos.tolist()):
                break

        outputs = torch.cat(outputs, dim=-1)
        
        return outputs # (bs, length)