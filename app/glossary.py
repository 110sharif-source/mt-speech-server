"""The glossary and the replacement table. Both are read for every sentence, so a change works at once.

Whisper takes only a short prompt: prompt and answer share 448 tokens. So not the whole glossary goes with a sentence,
but first the terms that sound like something in the live text, then the preferred ones, then the newest, until the
token budget is used up.
"""
import re

from rapidfuzz import fuzz, process

from . import store

TERMS, REPLACEMENTS = store.CONFIG / "glossary.json", store.CONFIG / "replacements.json"
HOTWORD_TOKENS = 160
PROMPT_TOKENS = 50  # For settings.initial_prompt. Together they leave over 200 tokens for the sentence itself.
SIMILAR = 72  # Percent, for a term to count as heard.
MAX_TERMS = 5000


def _clean(text, limit=120):
    if not isinstance(text, str):
        raise ValueError("text expected")
    text = " ".join(text.split())
    if not text or len(text) > limit:
        raise ValueError(f"text must have 1 to {limit} characters")
    return text


def terms():
    return store.read_json(TERMS, [])


def add(entries):
    """Entries are strings or {"term", "priority"}. A known term is updated, not doubled."""
    if not isinstance(entries, list) or not entries:
        raise ValueError("a list of terms is expected")
    cleaned = []
    for entry in entries:
        entry = {"term": entry} if isinstance(entry, str) else entry
        if not isinstance(entry, dict):
            raise ValueError("a term is a text or an object")
        cleaned.append({"term": _clean(entry.get("term")), "priority": bool(entry.get("priority"))})
    with store.LOCK:
        rows = {row["term"].casefold(): row for row in terms()}
        for row in cleaned:
            old = rows.pop(row["term"].casefold(), None)
            rows[row["term"].casefold()] = {**row, "added": old["added"] if old else store.now()}
        if len(rows) > MAX_TERMS:
            raise ValueError(f"at most {MAX_TERMS} terms")
        store.write_json(TERMS, list(rows.values()))
        return list(rows.values())


def remove(term):
    with store.LOCK:
        rows = terms()
        kept = [row for row in rows if row["term"].casefold() != term.strip().casefold()]
        if len(kept) == len(rows):
            return False
        store.write_json(TERMS, kept)
    return True


def runs_of(text, longest=6):
    """Every run of 1 to `longest` words of a text, written together, by its number of words."""
    words = re.findall(r"\w+", text.casefold())
    return {length: ["".join(words[i:i + length]) for i in range(len(words) - length + 1)]
            for length in range(1, min(longest, len(words)) + 1)}


def heard(term, runs):
    """How much the term resembles some run of words of the live text, 0 to 100. Runs one word shorter or up to two
    longer are tried too: long German compounds are often heard as two words."""
    size = len(term.split())
    target = re.sub(r"\W+", "", term).casefold()
    best = 0
    for length in range(max(1, size - 1), size + 3):
        found = process.extractOne(target, runs.get(length, ()), scorer=fuzz.ratio, score_cutoff=best)
        best = max(best, found[1]) if found else best
    return best


def select(live_text, count_tokens, budget=HOTWORD_TOKENS):
    rows = terms()
    runs = runs_of(live_text)
    scored = []
    for position, row in enumerate(rows):
        score = heard(row["term"], runs)
        scored.append((score if score >= SIMILAR else 0, bool(row.get("priority")), position, row["term"]))
    scored.sort(reverse=True)
    chosen, used = [], 0
    for *_, term in scored:
        cost = count_tokens(" " + term + ",")
        if used + cost > budget:
            if budget - used < 4:
                break
            continue
        chosen.append(term)
        used += cost
    return chosen


def replacements():
    return store.read_json(REPLACEMENTS, [])


def set_replacement(source, target):
    row = {"from": _clean(source), "to": _clean(target)}
    with store.LOCK:
        rows = [r for r in replacements() if r["from"].casefold() != row["from"].casefold()] + [row]
        store.write_json(REPLACEMENTS, rows)
    return rows


def remove_replacement(source):
    with store.LOCK:
        rows = replacements()
        kept = [r for r in rows if r["from"].casefold() != source.strip().casefold()]
        if len(kept) == len(rows):
            return False
        store.write_json(REPLACEMENTS, kept)
    return True


def apply_replacements(text):
    """Whole words only, longest first, in one pass: what was put in is not replaced again."""
    table = {row["from"].casefold(): row["to"] for row in replacements()}
    if not table:
        return text
    pattern = "|".join(re.escape(key) for key in sorted(table, key=len, reverse=True))
    return re.sub(rf"(?<!\w)(?:{pattern})(?!\w)", lambda m: table.get(m.group(0).casefold(), m.group(0)), text,
                  flags=re.IGNORECASE)
