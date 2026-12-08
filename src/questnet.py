"""QUEST-Net — QUEstionnaire-STructured Network for sentiment in open-ended survey feedback (original model).

Idea: a survey is not a bag of texts. Each respondent answers several open-ended questions *and* several
closed-ended rating questions. QUEST-Net uses that structure twice:

  Input side — questionnaire-structured field tokens
      token_f = GELU(W [ e_f ; s_f ; c_f ]) + r_f              f in {positive aspects, problems, suggestions}
        e_f  sentence embedding of the answer (frozen all-mpnet-base-v2; zero if nil or blank)
        s_f  answer status: answered / explicit nil ("No problems") / blank — a nil answer is evidence, not noise
        c_f  agricultural cue vector: delay, amount, procedure, praise, failure
        r_f  learned question-role embedding
      fusion of the field tokens: concat | gated | attention (chosen by cross-validation)

  Supervision side — closed-to-open auxiliary learning (CTOA)
      Besides the main head (human sentiment label, 400 responses), auxiliary heads predict the respondent's
      own closed-ended ratings (overall satisfaction + six service aspects) from the text. Ratings exist for
      every respondent, so the encoder is trained on all non-test respondents instead of the 400 labelled ones.
      At inference only the text is used.

  loss = CE_main(labelled) + lambda * mean_k CE_aux_k(rated),   class-balanced within every head

Interpretation: field occlusion — the drop in the predicted-class probability when one answer is blanked.
"""
import re

import numpy as np
import pandas as pd

from src.model_comparison import LABEL_IDS, LABELS, set_seed
from src.preprocess import is_nil_response

FIELD_COLS = ["C4_positive_clean", "C5_problems_clean", "C6_suggestions_clean"]
FIELD_NAMES = ["Positive aspects", "Problems", "Suggestions"]
AUX_COLS = ["C2_satisfaction_polarity", "C3_timeliness_polarity", "C3_amount_polarity", "C3_enrollment_ease_polarity",
            "C3_official_behavior_polarity", "C3_clarity_polarity", "C3_impact_polarity"]
CUES = {
    "delay": r"\b(delay\w*|late|pending|waiting|wait|slow|not (?:yet )?(?:received|credited|paid)|time\w*)\b",
    "amount": r"\b(insufficient|inadequate|low|less|small|limited|meagre|not enough|increase\w*|more (?:amount|money|support))\b",
    "procedure": r"\b(document\w*|paperwork|verification|verify|online|portal|office\w*|visit\w*|approval|kyc|aadhaar|bank\w*|registration|apply\w*|application)\b",
    "praise": r"\b(help\w*|useful|good|timely|easy|support\w*|benefit\w*|satisf\w*|quick\w*|reliable|relief)\b",
    "failure": r"\b(reject\w*|denied|discontinu\w*|stopp\w*|never|problem\w*|difficult\w*|bribe\w*|corrupt\w*|not (?:helpful|useful|working)|no (?:use|benefit|response))\b",
}
STATUS = ["answered", "nil", "blank"]


def field_status(value):
    if value is None or pd.isna(value) or not str(value).strip():
        return "blank"
    return "nil" if is_nil_response(value) else "answered"


def cue_vector(text):
    text = str(text).lower()
    return np.array([1.0 if re.search(p, text) else 0.0 for p in CUES.values()], dtype=np.float32)


def build_features(rows, encode):
    """rows: respondents (DataFrame). encode: list[str] -> (n, d). Returns arrays emb, status, cues, merged_emb, aux."""
    n = len(rows)
    status = np.zeros((n, 3, len(STATUS)), dtype=np.float32)
    cues = np.zeros((n, 3, len(CUES)), dtype=np.float32)
    texts, where = [], []
    for i, (_, row) in enumerate(rows.iterrows()):
        for f, col in enumerate(FIELD_COLS):
            st = field_status(row[col])
            status[i, f, STATUS.index(st)] = 1
            if st == "answered":
                cues[i, f] = cue_vector(row[col])
                texts.append(str(row[col]).strip()); where.append((i, f))
    vecs = encode(texts)
    emb = np.zeros((n, 3, vecs.shape[1]), dtype=np.float32)
    for (i, f), v in zip(where, vecs):
        emb[i, f] = v
    aux = np.full((n, len(AUX_COLS)), -1, dtype=np.int64)
    for k, col in enumerate(AUX_COLS):
        aux[:, k] = [LABEL_IDS.get(v, -1) if isinstance(v, str) else -1 for v in rows[col]]
    merged = encode([str(t) for t in rows["scheme_feedback_text"]]).astype(np.float32)
    return {"emb": emb, "status": status, "cues": cues, "merged_emb": merged, "aux": aux}


def _network(d_in, n_status, n_cues, n_aux, use_fields=True, fusion="concat", use_cues=True, use_status=True, hidden=128, heads=4, dropout=0.3):
    import torch
    from torch import nn

    class QUESTNet(nn.Module):
        def __init__(self):
            super().__init__()
            extra = (n_status if use_status else 0) + (n_cues if use_cues else 0)
            n_tok = 3 if use_fields else 1
            self.inp = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_in + (extra if use_fields else extra * 3), hidden), nn.GELU())
            self.role = nn.Parameter(torch.randn(n_tok, hidden) * 0.02)
            self.summary = nn.Parameter(torch.randn(1, 1, hidden) * 0.02)
            self.attn = nn.MultiheadAttention(hidden, heads, dropout=dropout, batch_first=True)
            self.norm = nn.LayerNorm(hidden)
            self.gate = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.Tanh(), nn.Linear(hidden // 2, 1, bias=False))
            width = {"attention": hidden, "concat": hidden * n_tok, "gated": hidden * n_tok + hidden}[fusion]
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(width, len(LABELS))
            self.aux_heads = nn.Linear(width, n_aux * len(LABELS))

        def encode(self, emb, status, cues, merged):
            if not use_fields:
                parts = [merged] + ([status.flatten(1)] if use_status else []) + ([cues.flatten(1)] if use_cues else [])
                tok = self.inp(torch.cat(parts, -1)).unsqueeze(1) + self.role
            else:
                parts = [emb] + ([status] if use_status else []) + ([cues] if use_cues else [])
                tok = self.inp(torch.cat(parts, -1)) + self.role
            if fusion == "concat":
                return tok.flatten(1)
            if fusion == "gated":
                g = torch.softmax(self.gate(tok).squeeze(-1), -1)
                return torch.cat([tok.flatten(1), (g.unsqueeze(-1) * tok).sum(1)], -1)
            seq = torch.cat([self.summary.expand(tok.size(0), -1, -1), tok], 1)
            out, _ = self.attn(seq, seq, seq)
            return self.norm(seq + out)[:, 0]

        def forward(self, emb, status, cues, merged):
            h = self.drop(self.encode(emb, status, cues, merged))
            return self.head(h), self.aux_heads(h).view(h.size(0), -1, len(LABELS))

    return QUESTNet()


def _balanced(y, w, n_classes):
    import torch
    counts = torch.zeros(n_classes).index_add_(0, y, w).clamp(min=1e-6)
    present = counts > 1e-6
    cw = torch.where(present, counts.sum() / (present.sum() * counts), torch.zeros_like(counts))
    return cw


class QUESTNetClassifier:
    """Hyperparameters are fixed in advance; design choices are made by cross-validation on training data only."""

    def __init__(self, seed=0, epochs=60, lr=1e-3, weight_decay=1e-2, batch_size=32, aux_weight=0.0, **arch):
        self.seed, self.epochs, self.lr, self.wd, self.bs, self.aux_weight, self.arch = seed, epochs, lr, weight_decay, batch_size, aux_weight, arch

    @staticmethod
    def _x(feats, idx):
        import torch
        return [torch.tensor(feats[k][idx]) for k in ("emb", "status", "cues", "merged_emb")]

    def fit(self, feats, idx, labels, weights=None, aux_idx=None):
        """idx/labels: labelled examples. aux_idx: extra respondents used only through their ratings (CTOA)."""
        import torch
        set_seed(self.seed)
        idx = np.asarray(idx)
        extra = np.array([], dtype=int) if (aux_idx is None or self.aux_weight == 0) else np.setdiff1d(np.asarray(aux_idx), idx)
        all_idx = np.concatenate([idx, extra]).astype(int)
        x = self._x(feats, all_idx)
        y = torch.tensor([LABEL_IDS[v] for v in labels] + [-1] * len(extra))
        w = torch.tensor(np.concatenate([np.ones(len(idx)) if weights is None else np.asarray(weights), np.zeros(len(extra))]).astype(np.float32))
        aux = torch.tensor(feats["aux"][all_idx])
        lab = y >= 0
        cw_main = _balanced(y[lab], w[lab], len(LABELS))
        cw_aux = torch.stack([_balanced(aux[:, k][aux[:, k] >= 0], torch.ones(int((aux[:, k] >= 0).sum())), len(LABELS)) for k in range(aux.shape[1])])
        heads = torch.arange(aux.shape[1])
        self.model = _network(feats["emb"].shape[-1], feats["status"].shape[-1], feats["cues"].shape[-1], aux.shape[1], **self.arch)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        ce = torch.nn.CrossEntropyLoss(reduction="none")
        g = torch.Generator().manual_seed(self.seed)
        self.model.train()
        for _ in range(self.epochs):
            for b in torch.randperm(len(y), generator=g).split(self.bs):
                logits, aux_logits = self.model(*[t[b] for t in x])
                yb, wb, mb = y[b], w[b], lab[b]
                loss = torch.zeros(())
                if mb.any():
                    wt = cw_main[yb[mb]] * wb[mb]
                    loss = (ce(logits[mb], yb[mb]) * wt).sum() / wt.sum().clamp(min=1e-6)
                if self.aux_weight > 0:   # all rating heads at once; missing ratings (-1) are masked
                    ab = aux[b]; mask = ab >= 0; tgt = ab.clamp(min=0)
                    per = ce(aux_logits.reshape(-1, len(LABELS)), tgt.reshape(-1)).view(tgt.shape)
                    wk = cw_aux[heads, tgt] * mask
                    present = mask.any(0)
                    if present.any():
                        head_loss = (per * wk).sum(0)[present] / wk.sum(0)[present].clamp(min=1e-6)
                        loss = loss + self.aux_weight * head_loss.mean()
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        return self

    def predict_proba(self, feats, idx):
        import torch
        self.model.eval()
        with torch.no_grad():
            return torch.softmax(self.model(*self._x(feats, idx))[0], -1).numpy()

    def field_occlusion(self, feats, idx):
        """Drop in the predicted-class probability when one answer is replaced by a blank answer."""
        base = self.predict_proba(feats, idx)
        top, rows = base.argmax(1), np.arange(len(idx))
        drops = []
        for f in range(feats["emb"].shape[1]):
            occ = {k: v.copy() for k, v in feats.items()}
            occ["emb"][idx, f] = 0; occ["cues"][idx, f] = 0; occ["status"][idx, f] = 0
            occ["status"][idx, f, STATUS.index("blank")] = 1
            drops.append(base[rows, top] - self.predict_proba(occ, idx)[rows, top])
        return np.stack(drops, 1)
