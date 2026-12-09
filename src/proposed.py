"""Proposed method: a questionnaire-aware, farmer-adapted, self-trained encoder for scheme-feedback sentiment.

Three components, each evaluated separately in scripts/08_qsi_modernbert.py:

1. Questionnaire-structured input (QSI). Survey answers are encoded together with the question they answer
   ("Positive aspects: ... | Problems: ... | Suggestions: ..."), and explicit nil answers such as "No major
   issues" are kept as "none" instead of being discarded. Baseline models see only the merged text, in which
   the question identity and the nil answers are lost.
2. Farmer-language adaptive pretraining (FLAP). The encoder continues masked-language-model pretraining on
   every open-ended answer in the survey (five questions, test respondents excluded) before fine-tuning.
3. Confidence-filtered self-training (CFST). A teacher ensemble labels the unlabelled feedback; predictions
   whose averaged probability exceeds a threshold are added, down-weighted, to the human labels to train
   the final student.
"""
import numpy as np
import pandas as pd

from src.model_comparison import LABEL_IDS, LABELS, device, free_gpu, set_seed
from src.preprocess import is_nil_response

FIELDS = [("C4_positive_clean", "Positive aspects"), ("C5_problems_clean", "Problems"), ("C6_suggestions_clean", "Suggestions")]
CORPUS_FIELDS = ["B5_first_experience_clean", "C4_positive_clean", "C5_problems_clean", "C6_suggestions_clean", "D4_challenge_clean"]


def structured_text(row):
    """Questionnaire-structured input for one respondent."""
    parts = []
    for col, name in FIELDS:
        value = row.get(col)
        if value is None or pd.isna(value) or not str(value).strip():
            value = "not answered"
        elif is_nil_response(value):
            value = "none"
        parts.append(f"{name}: {str(value).strip()}")
    return " | ".join(parts)


def farmer_corpus(master, exclude_rows):
    """Unique open-ended answers from all five free-text questions, excluding the given respondents."""
    keep = master[~(master.index + 2).isin(set(exclude_rows))]
    texts = set()
    for col in CORPUS_FIELDS:
        texts.update(str(v).strip() for v in keep[col].dropna() if str(v).strip())
    texts.update(structured_text(r) for _, r in keep[keep["scheme_feedback_text"].notna()].iterrows())
    return sorted(texts)


def adaptive_pretrain(corpus, backbone, out_dir, epochs=3, lr=5e-5, batch_size=32, max_len=96, mask_prob=0.3, seed=0):
    """Continue masked-language-model pretraining on the farmer corpus and save the adapted encoder."""
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling, get_linear_schedule_with_warmup

    set_seed(seed)
    dev = device()
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = AutoModelForMaskedLM.from_pretrained(backbone).to(dev)
    collator = DataCollatorForLanguageModeling(tokenizer, mlm_probability=mask_prob)
    if dev == "cuda":
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)
    steps = epochs * ((len(corpus) + batch_size - 1) // batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.06 * steps), steps)
    generator = torch.Generator().manual_seed(seed)
    losses = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = []
        for batch in torch.randperm(len(corpus), generator=generator).split(batch_size):
            enc = tokenizer([corpus[i] for i in batch], truncation=True, max_length=max_len)
            inputs = collator([{k: enc[k][j] for k in enc} for j in range(len(batch))])
            inputs = {k: v.to(dev) for k, v in inputs.items()}
            with autocast:
                loss = model(**inputs).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            epoch_loss.append(float(loss))
        losses.append(float(np.mean(epoch_loss)))
        print(f"    adaptive pretraining epoch {epoch + 1}: MLM loss {losses[-1]:.3f}")
    model.to("cpu")
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    free_gpu(model, optimizer)
    return losses


def finetune(train_x, train_y, test_x, seed, backbone, weights=None, epochs=4, lr=2e-5, batch_size=16, max_len=128):
    """Fine-tune a sequence classifier; returns class probabilities for test_x (columns in LABELS order).

    Identical to model_comparison.finetune_predict except for optional per-example weights and returning
    probabilities, so differences between variants come only from the inputs and training data.
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(seed)
    dev = device()
    tokenizer = AutoTokenizer.from_pretrained(backbone)
    model = AutoModelForSequenceClassification.from_pretrained(
        backbone, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=LABEL_IDS, ignore_mismatched_sizes=True,
    ).to(dev)

    x, y = list(train_x), torch.tensor([LABEL_IDS[v] for v in train_y])
    w = torch.ones(len(x)) if weights is None else torch.tensor(np.asarray(weights, dtype=np.float32))
    counts = torch.zeros(len(LABELS)).index_add_(0, y, w).clamp(min=1)
    class_w = (counts.sum() / (len(LABELS) * counts)).to(dev)
    loss_fn = torch.nn.CrossEntropyLoss(weight=class_w, reduction="none")
    if dev == "cuda":
        import bitsandbytes as bnb
        optimizer = bnb.optim.AdamW8bit(model.parameters(), lr=lr, weight_decay=0.01)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    autocast = torch.autocast("cuda", dtype=torch.bfloat16) if dev == "cuda" else torch.autocast("cpu", enabled=False)
    steps = epochs * ((len(x) + batch_size - 1) // batch_size)
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    generator = torch.Generator().manual_seed(seed)

    model.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(x), generator=generator).split(batch_size):
            enc = tokenizer([x[i] for i in batch], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
            with autocast:
                logits = model(**enc).logits
            yb, wb = y[batch].to(dev), w[batch].to(dev)
            loss = (loss_fn(logits.float(), yb) * wb).sum() / (class_w[yb] * wb).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

    model.eval()
    probs, texts = [], list(test_x)
    with torch.no_grad():
        for start in range(0, len(texts), 64):
            enc = tokenizer(texts[start:start + 64], truncation=True, max_length=max_len, padding=True, return_tensors="pt").to(dev)
            with autocast:
                probs.append(torch.softmax(model(**enc).logits.float(), -1).cpu().numpy())
    model.to("cpu")
    free_gpu(model, optimizer)
    return np.vstack(probs)


def to_labels(probs):
    return np.array([LABELS[i] for i in np.asarray(probs).argmax(1)])


def pseudo_labels(teacher_probs, threshold):
    """Average teacher probabilities; keep examples whose top probability reaches the threshold."""
    mean = np.mean(teacher_probs, axis=0)
    keep = mean.max(1) >= threshold
    return keep, to_labels(mean)
