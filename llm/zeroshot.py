"""Zero-shot rating prediction with an open instruction-tuned LLM (default: Qwen2.5-1.5B-Instruct).

The model is asked for the star rating (1-5). Instead of parsing generated text, its next-token
probabilities for the digits 1-5 are read directly: this gives a full distribution over stars,
never fails to parse, and needs a single forward pass per review. Digits are single, distinct
tokens in common LLM tokenizers, which is checked at load time. Star probabilities are then
summed into the three classes used throughout the project (1-2 Negative, 3 Neutral, 4-5 Positive).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

STARS = ["1", "2", "3", "4", "5"]
SYSTEM = "You are an expert at reading customer reviews."
INSTRUCTION = (
    "Here is an Amazon review of an espresso machine. How many stars (1 to 5) did the customer give?\n"
    "Answer with a single digit.\n\n"
    "Review:\n{review}"
)


@dataclass
class ZeroShotConfig:
    model_name: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_review_chars: int = 2000
    batch_size: int = 16
    dtype: str = "float16"


def build_prompt(tokenizer, review: str, cfg: ZeroShotConfig) -> str:
    text = review.strip()
    if len(text) > cfg.max_review_chars:
        text = text[: cfg.max_review_chars] + " ..."
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": INSTRUCTION.format(review=text)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def star_token_ids(tokenizer) -> list[int]:
    """Token id of each digit 1-5; each digit must encode to exactly one token, all distinct."""
    ids = []
    for d in STARS:
        toks = tokenizer.encode(d, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(f"digit {d!r} is not a single token: {toks}")
        ids.append(toks[0])
    if len(set(ids)) != 5:
        raise ValueError(f"digits share tokens: {ids}")
    return ids


def stars_to_classes(star_probs: np.ndarray) -> np.ndarray:
    """(n, 5) star probabilities -> (n, 3) Negative / Neutral / Positive probabilities."""
    return np.stack([star_probs[:, 0] + star_probs[:, 1], star_probs[:, 2],
                     star_probs[:, 3] + star_probs[:, 4]], axis=1)


def load(cfg: ZeroShotConfig):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    tok.padding_side = "left"                       # so the last position is the answer slot for every row
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    star_token_ids(tok)                             # fail early if the tokenizer is unsuitable
    dtype = getattr(torch, cfg.dtype) if device.type == "cuda" else torch.float32
    # load then cast: works the same across transformers versions (torch_dtype vs dtype keyword)
    model = AutoModelForCausalLM.from_pretrained(cfg.model_name).to(device=device, dtype=dtype).eval()
    return model, tok, device


@torch.no_grad()
def predict_star_proba(model, tokenizer, device, reviews, cfg: ZeroShotConfig, log=print) -> np.ndarray:
    """(n, 5) probabilities over 1-5 stars, renormalized over the five digit tokens."""
    ids = torch.tensor(star_token_ids(tokenizer), device=device)
    out = []
    reviews = list(reviews)
    for s in range(0, len(reviews), cfg.batch_size):
        prompts = [build_prompt(tokenizer, r, cfg) for r in reviews[s:s + cfg.batch_size]]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        logits = model(**enc).logits[:, -1, :].float()
        out.append(torch.softmax(logits[:, ids], dim=-1).cpu().numpy())
        if (s // cfg.batch_size) % 25 == 0:
            log(f"  zero-shot {min(s + cfg.batch_size, len(reviews))}/{len(reviews)}")
    return np.concatenate(out)
