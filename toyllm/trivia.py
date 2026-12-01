"""Short-answer trivia for GRPO: chat prompts and a checkable reward.

An answer counts as correct if any accepted alias appears in it as whole
words, after the usual TriviaQA/SQuAD normalization (lowercase, punctuation
and articles removed) applied to both sides. The chat model answers in full
sentences ("The capital of France is Paris."), so containment is needed
rather than exact match.

Containment is gameable — "Paris, Lyon or Nice" contains the right answer —
so the reward also requires the answer to finish (emit its end-of-turn
token) within the generation budget, and not to hedge between options with
"or". Training logs the hedge rate so any drift toward listing shows up.
"""
import re
import unicodedata

from toyllm.sft_data import chat_prompt_ids

SYSTEM_PROMPT = "You are a helpful assistant."

_PUNCT = re.compile(r"[^\w\s]|_")
_ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)  # H₂O -> H2O, ﬁ -> fi
    text = _PUNCT.sub(" ", text.lower())
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def usable_aliases(aliases: list[str]) -> list[str]:
    """Normalized, de-duplicated aliases, dropping ones too short to match
    meaningfully (a single letter would match inside any sentence)."""
    out = []
    for a in aliases:
        n = normalize(a)
        if n and (len(n) >= 2 or n.isdigit()) and n not in out:
            out.append(n)
    return out


def is_correct(response: str, aliases: list[str]) -> bool:
    """aliases must already be normalized (see usable_aliases)."""
    padded = f" {normalize(response)} "
    return any(f" {a} " in padded for a in aliases)


def hedges(response: str) -> bool:
    return " or " in f" {normalize(response)} "


def reward(response: str, terminated: bool, aliases: list[str]) -> float:
    return float(terminated and not hedges(response) and is_correct(response, aliases))


def prompt_ids(tok, question: str) -> list[int]:
    return chat_prompt_ids(tok, [{"role": "system", "content": SYSTEM_PROMPT},
                                 {"role": "user", "content": question}])


def answer_text(tok, completion: list[int]) -> str:
    """Decoded answer, without the end-of-turn token."""
    if completion and completion[-1] == tok.eos_id:
        completion = completion[:-1]
    return tok.decode(completion).strip()
