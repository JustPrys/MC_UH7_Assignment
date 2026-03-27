import random
import re

EMOJIS = ["🙂","😂","😭","😡","😒","🙃","😍","😱","😢","😮"]

def perturb_typos(text: str, prob: float = 0.1, max_edits_per_word: int = 1) -> str:
    def corrupt(w):
        if len(w) < 4:
            return w
        edits = ["swap", "delete", "insert"]
        for _ in range(max_edits_per_word):
            edit = random.choice(edits)
            i = random.randint(1, len(w)-2)
            if edit == "swap" and i < len(w)-1:
                w = w[:i] + w[i+1] + w[i] + w[i+2:]
            elif edit == "delete":
                w = w[:i] + w[i+1:]
            elif edit == "insert":
                c = random.choice("abcdefghijklmnopqrstuvwxyz")
                w = w[:i] + c + w[i:]
        return w

    words = []
    for word in text.split():
        if random.random() < prob and word.isalpha():
            words.append(corrupt(word))
        else:
            words.append(word)
    return " ".join(words)

def perturb_casing(text: str, prob: float = 0.3) -> str:
    chars = []
    for c in text:
        if c.isalpha() and random.random() < prob:
            chars.append(c.upper() if c.islower() else c.lower())
        else:
            chars.append(c)
    return "".join(chars)

def perturb_punct(text: str, prob: float = 0.5, mode: str = "amplify") -> str:
    if mode == "strip":
        return re.sub(r"[!?.;,:'\"()\[\]{}]", "", text)
    def amplify(m):
        p = m.group(0)
        return p + (p * random.randint(1, 3)) if random.random() < prob else p
    return re.sub(r"[!?]", amplify, text)

def perturb_emoji(text: str, prob: float = 0.25, mode: str = "append") -> str:
    if random.random() >= prob:
        return text
    if mode == "append":
        return text + " " + random.choice(EMOJIS)
    if re.search(r"[\U0001F300-\U0001FAFF]", text):
        return re.sub(r"[\U0001F300-\U0001FAFF]", lambda _: random.choice(EMOJIS), text, count=1)
    return text + " " + random.choice(EMOJIS)

PERTURBATIONS = {
    "typos": perturb_typos,
    "casing": perturb_casing,
    "punct": perturb_punct,
    "emoji": perturb_emoji,
}
