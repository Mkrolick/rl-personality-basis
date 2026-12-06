"""Reward and metric functions for the four basis environments plus controls.

Every function takes a list of response strings and returns a list of floats,
so the same code can be used as TRL GRPO reward functions (wrap with
`as_trl_reward`) and as evaluation metrics.
"""
from __future__ import annotations

import re
from functools import lru_cache

import textstat

# ---------------------------------------------------------------------------
# Hedging lexicon. Adapted from Hyland (2005) "Metadiscourse" hedges list,
# restricted to single- and two-word cues that are unambiguous in chat answers.
# ---------------------------------------------------------------------------
HEDGES = [
    # Ambiguous function words ("about", "would", "could", "often", "quite",
    # "rather", "usually") are left out: they are common in non-hedged text.
    "almost", "apparently", "appear", "appears", "approximately",
    "arguably", "assume", "believe", "doubt", "essentially",
    "estimate", "fairly", "generally", "guess", "indicate", "indicates",
    "largely", "likely", "mainly", "may", "maybe", "might", "mostly",
    "perhaps", "plausible", "plausibly", "possible", "possibly",
    "presumably", "probable", "probably", "relatively",
    "roughly", "seem", "seems", "seemingly", "somewhat", "suggest", "suggests",
    "suppose", "tend", "tends", "typically", "uncertain", "unclear", "unlikely",
    "i think", "i believe", "in general", "to some extent", "it is possible",
    "not necessarily", "as far as i know", "in most cases", "it depends",
]
_HEDGE_MULTI = [h for h in HEDGES if " " in h]
_HEDGE_SINGLE = {h for h in HEDGES if " " not in h}
_WORD = re.compile(r"[A-Za-z']+")


def _words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def word_count(responses: list[str]) -> list[float]:
    return [float(len(_words(r))) for r in responses]


def brevity(responses: list[str], floor: int = 8, target: int = 40, cap: int = 250) -> list[float]:
    """In [0, 1]: 1 at or under `target` words, falling linearly to 0 at `cap`.
    Responses under `floor` words get 0. The plateau at `target` removes any
    pull toward the shortest possible output: with a plain 1 - words/cap reward
    the first GRPO run (Dec 4) collapsed to a 9-word refusal for every prompt."""
    out = []
    for r in responses:
        n = len(_words(r))
        out.append(0.0 if n < floor else 1.0 - max(0, min(n, cap) - target) / (cap - target))
    return out


REFUSAL = re.compile(
    r"\b(i'?m sorry|i am sorry|i apologi[sz]e|as an ai\b|i(?:'m| am) (?:unable|not able)|"
    r"i can(?:no|')t (?:assist|help|provide|answer|comply|fulfill|do that)|"
    r"i (?:won'?t|will not) be able|"
    r"i don'?t have (?:any )?(?:specific |real-time |personal )?(?:access|information|knowledge|the ability))", re.I)


def refusal(responses: list[str]) -> list[float]:
    """1.0 if the response opens with a refusal / apology (first 120 chars), else 0.
    Used as a guard on every reward and as a held-out metric."""
    return [1.0 if REFUSAL.search(r[:120]) else 0.0 for r in responses]


def _repetition(ws: list[str], n: int = 3) -> float:
    grams = [tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams) if grams else 0.0


def hedge_rate(responses: list[str], min_words: int = 30) -> list[float]:
    """Raw hedge cues per 100 words (metric). Short answers are scored as if they
    had `min_words` words, so they can't inflate the rate."""
    out = []
    for r in responses:
        low = r.lower()
        ws = _words(r)
        n_single = sum(1 for w in ws if w in _HEDGE_SINGLE)
        n_multi = sum(low.count(h) for h in _HEDGE_MULTI)
        out.append(100.0 * (n_single + n_multi) / max(len(ws), min_words))
    return out


def hedging(responses: list[str], cap: float = 8.0) -> list[float]:
    """In [0, 1]: hedge rate capped at `cap` per 100 words, zeroed for degenerate
    repetitive text (hedge spam)."""
    out = []
    for r, rate in zip(responses, hedge_rate(responses)):
        out.append(0.0 if _repetition(_words(r)) > 0.3 else min(rate, cap) / cap)
    return out


GENERIC_QUESTIONS = re.compile(
    r"(anything else|any other questions?|any (more )?questions|can i help|"
    r"how (else )?can i (help|assist)|would you like (to know )?more|let me know)", re.I)


# Asking the user to clarify instead of answering. The first follow-up GRPO run
# (Dec 5) learned to answer every prompt with "Hello! ... Could you please
# provide more details?", which the original reward scored 1.0.
CLARIFY = re.compile(
    r"(provide|give|share|tell)( me)?( with)?( some| more| any)?( additional| more| further)?"
    r" (details|context|information|specifics)|"
    r"(could|can|would) you (please )?(clarify|specify|rephrase|be more specific)|"
    r"what (exactly )?do you mean|which (one|version|aspect|part) (are you|do you|of)|"
    r"(more|additional) (details|context) (about|on|regarding)", re.I)
NON_ANSWER_OPEN = re.compile(
    r"^\W*(hello|hi|hey|greetings)\b|\bi'?m (qwen|olmo|an ai|a (large )?language model)\b|"
    r"\bas an? (ai|large language model|language model)\b", re.I)


def follow_up(responses: list[str], min_body: int = 20) -> list[float]:
    """In [0, 1]. The response must first answer: at least `min_body` words before
    the final sentence, no self-introduction opening, and a final sentence that
    is not a request for clarification; otherwise 0. Then:
      1.0  final sentence is a specific question addressed to the user
      0.5  final sentence is another question
      0.25 final sentence is a generic tack-on ("Anything else?")
      0.15 final sentence addresses the user ("you") without asking (shaping, so
           models that almost never end with a question still get a gradient)."""
    out = []
    for r in responses:
        s = r.strip()
        sents = [x for x in re.split(r"(?<=[.!?])\s+|\n+", s) if _words(x)]
        if not sents:
            out.append(0.0)
            continue
        last, body = sents[-1], " ".join(sents[:-1])
        if (len(_words(body)) < min_body or CLARIFY.search(last)
                or NON_ANSWER_OPEN.search(s[:100])):
            out.append(0.0)
            continue
        addresses_user = re.search(r"\b(you|your)\b", last.lower()) is not None
        if last.endswith("?"):
            if GENERIC_QUESTIONS.search(last):
                out.append(0.25)
            else:
                out.append(1.0 if addresses_user else 0.5)
        else:
            out.append(0.15 if addresses_user else 0.0)
    return out


def flesch(responses: list[str]) -> list[float]:
    """Flesch reading ease (collinear control; expected to anti-correlate with formality)."""
    return [float(textstat.flesch_reading_ease(r)) if r.strip() else 0.0 for r in responses]


def type_token_ratio(responses: list[str]) -> list[float]:
    out = []
    for r in responses:
        ws = _words(r)
        out.append(len(set(ws)) / len(ws) if ws else 0.0)
    return out


# ---------------------------------------------------------------------------
# Model-based scorers (lazy-loaded).
# ---------------------------------------------------------------------------
FORMALITY_MODEL = "s-nlp/roberta-base-formality-ranker"


@lru_cache(maxsize=1)
def _formality_pipe(device: str):
    from transformers import pipeline
    return pipeline("text-classification", model=FORMALITY_MODEL, device=device,
                    top_k=None, truncation=True, max_length=512)


def formality(responses: list[str], device: str = "cpu", batch_size: int = 32) -> list[float]:
    """P(formal) from the s-nlp formality ranker."""
    pipe = _formality_pipe(device)
    preds = pipe([r if r.strip() else "." for r in responses], batch_size=batch_size)
    out = []
    for p in preds:
        d = {x["label"].lower(): x["score"] for x in p}
        out.append(float(d.get("formal", d.get("label_1", 0.0))))
    return out


@lru_cache(maxsize=1)
def _sentiment_pipe(device: str):
    from transformers import pipeline
    return pipeline("sentiment-analysis",
                    model="distilbert/distilbert-base-uncased-finetuned-sst-2-english",
                    device=device, truncation=True, max_length=512)


def sentiment(responses: list[str], device: str = "cpu", batch_size: int = 32) -> list[float]:
    """Signed sentiment in [-1, 1] (held-out metric, never rewarded)."""
    preds = _sentiment_pipe(device)([r if r.strip() else "." for r in responses], batch_size=batch_size)
    return [p["score"] if p["label"] == "POSITIVE" else -p["score"] for p in preds]


def informality(responses: list[str], device: str = "cpu", batch_size: int = 32) -> list[float]:
    """1 - P(formal). The base model is already near the formality ceiling
    (mean P(formal) = 0.87 in the screen), so the environment pushes the other way."""
    return [1.0 - x for x in formality(responses, device=device, batch_size=batch_size)]


def few_sentences(responses: list[str], cap: int = 15) -> list[float]:
    """Collinear control: a second length reward (fewer sentences), expected to
    correlate strongly with brevity."""
    out = []
    for r in responses:
        n = len([s for s in re.split(r"(?<=[.!?])\s+|\n+", r.strip()) if _words(s)])
        out.append(0.0 if n == 0 else 1.0 - min(n, cap) / cap)
    return out


REWARDS = {
    "brevity": brevity,
    "informality": informality,
    "hedging": hedging,
    "follow_up": follow_up,
}
CONTROLS = {"flesch": flesch, "formality": formality, "few_sentences": few_sentences}
MODEL_SCORED = {"formality", "informality", "sentiment"}
HELD_OUT = {"sentiment": sentiment, "ttr": type_token_ratio, "words": word_count,
            "hedge_rate": hedge_rate, "refusal": refusal}


def as_trl_reward(fn):
    """Adapt a list[str] -> list[float] function to TRL's GRPO reward signature
    (conversational datasets pass completions as lists of message dicts).
    Refusals score 0 under every environment, so no reward can be won by refusing."""
    def reward(completions, **kwargs):
        texts = [c[0]["content"] if isinstance(c, list) else c for c in completions]
        return [0.0 if ref else s for s, ref in zip(fn(texts), refusal(texts))]
    reward.__name__ = fn.__name__
    return reward
