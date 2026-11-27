"""Measure test-set inference time of the three Midterm models and of RQ1 threshold decoding.

Run from ati_final (needs the data in data/, a CUDA GPU and data/ckpt/phobert_text_pw_sqrt_ep12_best.pt):
    python -m src.measure_inference
Writes results/tables/inference_time.csv. Times are the median of several runs after one warm-up run and
cover the 2,067 test comments from cleaned text to probabilities (PhoBERT: from word-segmented text, since
VnCoreNLP segmentation is cached; its cost is reported separately in the notes).

- TF-IDF + LR: the selected configuration is refitted (2-3 s) and timed on vectorising + predict_proba (CPU).
- BiLSTM: no weights were saved; inference time depends only on the architecture and the input lengths, so the
  same architecture and training vocabulary are timed with freshly initialised weights (GPU).
- PhoBERT-base: the saved checkpoint of the selected run; its test probabilities are compared with the saved ones.
- RQ1 decoding: applying the frozen thresholds to the saved test probabilities (CPU).
"""
import collections
import json
import re
import statistics
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from torch.nn.utils.rnn import pack_padded_sequence

from .data import NUM_LABELS, SEED, label_matrix, load_all
from .metrics import load_preds
from .preprocess import emoji_to_text, normalize

ROOT = Path(__file__).resolve().parent.parent


def timed(fn, repeats, cuda=False):
    fn()  # warm-up
    out = []
    for _ in range(repeats):
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if cuda:
            torch.cuda.synchronize()
        out.append(time.perf_counter() - t0)
    return statistics.median(out)


def tfidf_lr(data, Y):
    tok = r"(?u)\b\w+\b|[^\w\s]"  # configs/tfidf_lr.json
    vec = TfidfVectorizer(lowercase=True, token_pattern=tok, ngram_range=(1, 2), min_df=2, sublinear_tf=True)
    Xtr = vec.fit_transform(data["train"].clean)
    clf = OneVsRestClassifier(LogisticRegression(C=4, class_weight="balanced", solver="liblinear", max_iter=200,
                                                 random_state=SEED)).fit(Xtr, Y["train"])
    texts = data["test"].clean
    return timed(lambda: clf.predict_proba(vec.transform(texts)), repeats=5)


class BiLSTM(nn.Module):  # notebooks/03_bilstm.ipynb
    def __init__(self, vocab, emb=200, hid=128, n_out=NUM_LABELS, drop=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.rnn = nn.LSTM(emb, hid, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(drop)
        self.fc = nn.Linear(4 * hid, n_out)

    def forward(self, x, lens):
        e = self.drop(self.emb(x))
        out, _ = self.rnn(pack_padded_sequence(e, lens.cpu(), batch_first=True, enforce_sorted=False))
        out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mask = (x != 0).unsqueeze(-1)
        mx = out.masked_fill(~mask, -1e4).max(1).values
        mean = (out * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(self.drop(torch.cat([mx, mean], 1)))


def bilstm(data, dev):
    pat = re.compile(r"\b\w+\b|[^\w\s]")
    tok = lambda t: pat.findall(t.lower())
    max_len = 100
    cnt = collections.Counter(w for t in data["train"].clean for w in tok(t))
    itos = ["<pad>", "<unk>"] + [w for w, c in cnt.most_common() if c >= 2]
    stoi = {w: i for i, w in enumerate(itos)}
    torch.manual_seed(SEED)
    model = BiLSTM(len(itos)).to(dev).eval()
    texts = list(data["test"].clean)

    @torch.no_grad()
    def run():
        ids = [[stoi.get(w, 1) for w in tok(t)][:max_len] or [1] for t in texts]
        lens = torch.tensor([len(x) for x in ids])
        X = torch.zeros(len(ids), max_len, dtype=torch.long)
        for i, x in enumerate(ids):
            X[i, :len(x)] = torch.tensor(x)
        for i in range(0, len(X), 512):
            torch.sigmoid(model(X[i:i + 512].to(dev), lens[i:i + 512])).cpu()
    return timed(run, repeats=5, cuda=dev.type == "cuda"), len(itos)


def phobert(data, dev):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    from .segment import segmented_split
    from .train_phobert import CHECKPOINT, encode, predict
    run_name = "phobert_text_pw_sqrt_ep12"
    texts = data["test"].text.map(normalize).map(emoji_to_text).tolist()
    seg = segmented_split("test", texts, "emojitext")  # cached VnCoreNLP output
    tok = AutoTokenizer.from_pretrained(CHECKPOINT)
    model = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT, num_labels=NUM_LABELS, problem_type="multi_label_classification").to(dev)
    model.load_state_dict(torch.load(ROOT / "data" / "ckpt" / f"{run_name}_best.pt", map_location=dev))
    out = {}

    def run():
        ids = encode(tok, seg, 128)
        out["p"] = predict(model, ids, tok.pad_token_id, dev)
    secs = timed(run, repeats=3, cuda=dev.type == "cuda")
    _, _, p_saved = load_preds(ROOT / "results" / "preds" / f"{run_name}_test.npz")
    return secs, float(np.abs(out["p"] - p_saved).max())


def decoding():
    z = np.load(ROOT / "results" / "rq1" / "preds" / "phobert_text_pw_sqrt_ep12_test_decoded.npz", allow_pickle=False)
    p, th = z["probability_vector"], z["thresholds_per_label"]
    return timed(lambda: (p >= th).astype(np.int8), repeats=50)


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "CPU"
    data = load_all()
    for s in data:
        data[s] = data[s].assign(clean=data[s].text.map(normalize))
    Y = {s: label_matrix(df) for s, df in data.items()}
    n = len(data["test"])
    t_lr = tfidf_lr(data, Y)
    t_bi, vocab = bilstm(data, dev)
    t_ph, diff = phobert(data, dev)
    t_dec = decoding()
    rows = [
        {"model": "TF-IDF + LR", "device": "CPU", "seconds": t_lr,
         "note": "vectorise + predict_proba; selected configuration refitted"},
        {"model": "BiLSTM", "device": gpu, "seconds": t_bi,
         "note": f"tokenise + forward pass; same architecture and vocabulary ({vocab} tokens), fresh weights"},
        {"model": "PhoBERT-base", "device": gpu, "seconds": t_ph,
         "note": f"tokenise + forward pass from cached word segmentation; saved checkpoint, max |p - saved p| = {diff:.1e}"},
        {"model": "RQ1 threshold decoding", "device": "CPU", "seconds": t_dec,
         "note": "apply 28 frozen thresholds to saved probabilities"},
    ]
    df = pd.DataFrame(rows)
    df.insert(2, "n_comments", n)
    df["ms_per_comment"] = 1000 * df.seconds / n
    out = ROOT / "results" / "tables" / "inference_time.csv"
    df.round(6).to_csv(out, index=False)
    print(df.to_string(index=False))
    print("->", out)


if __name__ == "__main__":
    main()
