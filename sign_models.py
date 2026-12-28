"""Six sign language models in PyTorch, run on random data.
pip install torch
python sign_models.py
"""
import torch
import torch.nn as nn

N_LETTERS, N_WORDS, VOCAB = 5, 50, 1000
FRAMES, POINTS = 60, 93
FEATS = POINTS * 3  # 279


# 1. MLP: one still frame (batch, 126) -> letter
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(126, 128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, N_LETTERS),
        )

    def forward(self, x):
        return self.net(x)


# 2 and 3. GRU / BiLSTM: (batch, 60, 279) -> word
class RecurrentNet(nn.Module):
    def __init__(self, bilstm=False):
        super().__init__()
        cls = nn.LSTM if bilstm else nn.GRU
        self.rnn = cls(FEATS, 128, num_layers=2, batch_first=True,
                       bidirectional=bilstm, dropout=0.3)
        self.head = nn.Linear(256 if bilstm else 128, N_WORDS)

    def forward(self, x):
        out, _ = self.rnn(x)
        # average over time (works for both directions)
        return self.head(out.mean(dim=1))


# 4. Transformer: (batch, 60, 279) -> word
class SignTransformer(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.proj = nn.Linear(FEATS, d)
        self.pos = nn.Parameter(torch.randn(1, FRAMES, d) * 0.02)  # frame order
        layer = nn.TransformerEncoderLayer(d, nhead=4, dim_feedforward=256,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=3)
        self.head = nn.Linear(d, N_WORDS)

    def forward(self, x):
        h = self.encoder(self.proj(x) + self.pos)
        return self.head(h.mean(dim=1))


# 5. ST-GCN (simplified): (batch, 3, 60, 93) -> word
def adjacency(edges, n=POINTS):
    a = torch.eye(n)
    for i, j in edges:
        a[i, j] = a[j, i] = 1
    d = a.sum(1).pow(-0.5)
    return d[:, None] * a * d[None, :]  # normalised


# Example edges: only the two hands (points 0-20 and 21-41).
# Add your own pose and face connections for points 42-92.
HAND = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
        (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15),
        (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]
EDGES = HAND + [(i + 21, j + 21) for i, j in HAND]


class STBlock(nn.Module):
    def __init__(self, c_in, c_out, A):
        super().__init__()
        self.register_buffer("A", A)
        self.spatial = nn.Conv2d(c_in, c_out, 1)
        self.temporal = nn.Conv2d(c_out, c_out, (9, 1), padding=(4, 0))
        self.norm = nn.BatchNorm2d(c_out)

    def forward(self, x):
        x = torch.einsum("bctv,vw->bctw", self.spatial(x), self.A)  # joints
        return torch.relu(self.norm(self.temporal(x)))             # time


class STGCN(nn.Module):
    def __init__(self):
        super().__init__()
        A = adjacency(EDGES)
        self.blocks = nn.Sequential(STBlock(3, 32, A), STBlock(32, 64, A),
                                    STBlock(64, 128, A))
        self.head = nn.Linear(128, N_WORDS)

    def forward(self, x):
        return self.head(self.blocks(x).mean(dim=(2, 3)))


# 6. Encoder-decoder: (batch, 60, 279) + words so far -> next word
class SignToText(nn.Module):
    def __init__(self, d=128, max_len=30):
        super().__init__()
        self.proj = nn.Linear(FEATS, d)
        self.frame_pos = nn.Parameter(torch.randn(1, FRAMES, d) * 0.02)
        self.embed = nn.Embedding(VOCAB, d)
        self.word_pos = nn.Parameter(torch.randn(1, max_len, d) * 0.02)
        self.core = nn.Transformer(d, nhead=4, num_encoder_layers=2,
                                   num_decoder_layers=2, dim_feedforward=256,
                                   batch_first=True)
        self.head = nn.Linear(d, VOCAB)

    def forward(self, frames, tokens):
        src = self.proj(frames) + self.frame_pos
        n = tokens.size(1)
        tgt = self.embed(tokens) + self.word_pos[:, :n]
        # True = hidden, so a word cannot peek at later words
        mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)
        return self.head(self.core(src, tgt, tgt_mask=mask))


def train_step(model, inputs, target):
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    out = model(*inputs)
    loss = nn.functional.cross_entropy(out.reshape(-1, out.size(-1)),
                                       target.reshape(-1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    return tuple(out.shape), loss.item()


if __name__ == "__main__":
    B = 8
    seq = torch.randn(B, FRAMES, FEATS)
    words = torch.randint(0, N_WORDS, (B,))
    sentence = torch.randint(0, VOCAB, (B, 13))

    # (batch, frames, points, xyz) -> (batch, xyz, frames, points)
    graph = seq.reshape(B, FRAMES, POINTS, 3).permute(0, 3, 1, 2)

    runs = {
        "MLP": (MLP(), (torch.randn(B, 126),), torch.randint(0, N_LETTERS, (B,))),
        "GRU": (RecurrentNet(), (seq,), words),
        "BiLSTM": (RecurrentNet(bilstm=True), (seq,), words),
        "Transformer": (SignTransformer(), (seq,), words),
        "ST-GCN": (STGCN(), (graph,), words),
        "Encoder-decoder": (SignToText(), (seq, sentence[:, :-1]), sentence[:, 1:]),
    }
    for name, (model, inputs, target) in runs.items():
        shape, loss = train_step(model, inputs, target)
        print(f"{name:16s} output {shape}  loss {loss:.2f}")