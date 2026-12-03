import torch
from torch import nn
from vocab import Vocab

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
            padding_idx=vocab.pad_idx
        )

        self.encoder = nn.LSTM(
            input_size=d_model, 
            hidden_size=d_model,
            num_layers=n_encoder,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )

        self.tgt_embedding = nn.Embedding(
            num_embeddings=vocab.total_tgt_tokens,
            embedding_dim=2*d_model,
            padding_idx=vocab.pad_idx
        )

        self.decoder = nn.LSTM(
            input_size=2*d_model,
            hidden_size=2*d_model,
            num_layers=n_decoder,
            batch_first=True,
            bidirectional=False,
            dropout=dropout
        )

        self.output_head = nn.Linear(in_features=2*d_model, out_features=vocab.total_tgt_tokens)
        self.loss_function = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)

    def forward(self, x, y):
        embedded_x = self.src_embedding(x)
        bs, l, dim = embedded_x.shape

        enc_step_state = torch.zeros(2*self.n_encoder, bs, dim).to(device=x.device)
        enc_cell = torch.zeros_like(enc_step_state).to(device=x.device)

        hidden_states = []
        for ith in range(l):
            if len(enc_step_state.shape) > 3:
                enc_step_state = enc_step_state.reshape(self.n_encoder, bs, -1)
                enc_step_state = enc_step_state.reshape(self.n_encoder, bs, 2,-1)
                enc_step_state = enc_step_state.reshape(2*self.n_encoder, bs, dim)

            if len(enc_cell.shape) > 3:
                enc_cell = enc_cell.reshape(self.n_encoder, bs, -1)
                enc_cell = enc_cell.reshape(self.n_encoder, bs, 2,-1)
                enc_cell = enc_cell.reshape(2*self.n_encoder, bs, dim)

            _, (enc_step_state, enc_cell) = self.encoder(embedded_x[:, ith].unsqueeze(1),
                                                         (enc_step_state, enc_cell))
            enc_step_state = enc_step_state.reshape(self.n_encoder, 2, bs, -1)
            enc_step_state = enc_step_state.permute(0,2,1,-1).reshape(self.n_encoder, bs, 1, -1)

            enc_cell = enc_cell.reshape(self.n_encoder, 2, bs, -1)
            enc_cell = enc_cell.permute(0,2,1,-1).reshape(self.n_encoder, bs, 1, -1)
            hidden_states.append(enc_step_state)

        enc_hidden_state = torch.cat(hidden_states, dim=2)

        # Decoder
        dec_hidden_state = enc_hidden_state[:self.n_decoder,:,-1,:] # Last state
        dec_cell = torch.zeros_like(dec_hidden_state).to(device=x.device)
        _, tgt_len = y.shape
        logits = []

        for ith in range(tgt_len-1):
            y_ith = y[:, ith].unsqueeze(-1)
            dec_hidden_state, dec_cell = self.forward_step(y_ith, dec_hidden_state, dec_cell)

            last_dec_state = dec_hidden_state[-1]
            logit = self.output_head(last_dec_state)
            logits.append(logit)

        logits = torch.stack(logits, dim=1)
        loss = self.loss_function(logits.reshape(-1, self.vocab.total_tgt_tokens),
                                  y[:, 1:].reshape(-1,)) # Exclude BOS_token at sequence's head
        
        return loss

    def forward_step(self, y, dec, cell):
        embedded_y = self.tgt_embedding(y)
        _, (dec, cell) = self.decoder(embedded_y, (dec.contiguous(), cell.contiguous()))

        return dec, cell

    def predict(self, x):
        embedded_x = self.src_embedding(x)
        bs, l, dim = embedded_x.shape

        enc_step_state = torch.zeros(2*self.n_encoder, bs, dim).to(x.device)
        enc_cell = torch.zeros_like(enc_step_state).to(x.device)
        hidden_states = []
        for ith in range(l):
            if len(enc_step_state.shape) > 3:
                enc_step_state = enc_step_state.reshape(self.n_encoder, bs, -1)
                enc_step_state = enc_step_state.reshape(self.n_encoder, bs, 2,-1)
                enc_step_state = enc_step_state.reshape(2*self.n_encoder, bs, dim)

            if len(enc_cell.shape) > 3:
                enc_cell = enc_cell.reshape(self.n_encoder, bs, -1)
                enc_cell = enc_cell.reshape(self.n_encoder, bs, 2,-1)
                enc_cell = enc_cell.reshape(2*self.n_encoder, bs, dim)

            _, (enc_step_state, enc_cell) = self.encoder(embedded_x[:, ith].unsqueeze(1), 
                                                    (enc_step_state, enc_cell))
            enc_step_state = enc_step_state.reshape(self.n_encoder, 2, bs, -1)
            enc_step_state = enc_step_state.permute(0,2,1,-1).reshape(self.n_encoder, bs, 1, 2*dim)
            
            enc_cell = enc_cell.reshape(self.n_encoder, 2, bs, -1)
            enc_cell = enc_cell.permute(0,2,1,-1).reshape(self.n_encoder, bs, 1, -1)
            hidden_states.append(enc_step_state)

        enc_hidden_state = torch.cat(hidden_states, dim=2)

        # Decoder
        dec_hidden_state = enc_hidden_state[:self.n_decoder,:,-1,:].to(x.device)
        dec_cell = torch.zeros_like(dec_hidden_state).to(x.device)
        y_ith = (self.vocab.bos_idx * torch.ones((bs, 1))).long().to(x.device) # (bs, 1)
        mark_eos = torch.zeros_like(y_ith).bool()

        outputs= []
        while True:
            dec_hidden_state, dec_cell = self.forward_step(y_ith, dec_hidden_state, dec_cell)

            last_dec_state = dec_hidden_state[-1]
            logit = self.output_head(last_dec_state)
            y_ith = logit.argmax(dim=-1)
            outputs.append(y_ith)

            mark_eos |= (y_ith == self.vocab.eos_idx)

            if all(mark_eos.tolist()):
                break

        outputs = torch.stack(outputs, dim=-1)
        return outputs # (bs, length)

        