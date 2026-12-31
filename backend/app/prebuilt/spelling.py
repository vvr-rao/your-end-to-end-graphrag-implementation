"""One key and one US label for the spellings of a class name.

`spelling_key` is equal for labels that differ only by US / UK spelling, plural,
possessive, spacing, case or punctuation: 'AccumulatedAmortisation' and
'Accumulated amortization', 'ShareholdersMeeting' and "Shareholder's meeting".
`us_label` writes a label with US spelling and keeps its form otherwise.
Rules and short word lists; no model is asked.
"""
from __future__ import annotations

import re

_TOKEN = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+|[^\W\d_]+")
_POSSESSIVE = re.compile(r"(?<=[A-Za-z])['\u2019]s?(?![A-Za-z])")

# Words in -ise that are not a UK spelling of -ize ('exercise', 'enterprise').
_KEEP_ISE = frozenset("""advertise advise anise appraise apprise arise braise bruise chastise chemise circumcise
comprise compromise concise cruise demise despise devise disguise enterprise excise exercise expertise franchise
guise improvise incise likewise malaise merchandise mortise noise otherwise paradise poise porpoise praise precise
premise promise raise reprise revise rise supervise surmise surprise televise tortoise treatise turquoise upraise
valise wise""".split())
_ISE = re.compile(r"^(\w{2,}?)is(e|ed|es|er|ers|ing|able|ation|ations|ational)$")
_YSE = re.compile(r"^(anal|paral|catal|electrol|hydrol)ys(e|ed|er|ers|ing)$")
_OUR = re.compile(r"^(arm|behavi|cand|clam|col|enamel|endeav|fav|flav|harb|hon|hum|lab|neighb|od|parl|ranc|rig|rum|"
                  r"sav|splend|tum|val|vap|vig)our(\w*)$")
_DOUBLED = re.compile(r"^(cancel|channel|counsel|dial|equal|fuel|label|level|marshal|model|signal|total|travel)"
                      r"l(ed|er|ers|ing|ings)$")
_WORDS = {
    "acknowledgement": "acknowledgment", "ageing": "aging", "aluminium": "aluminum", "artefact": "artifact",
    "calibre": "caliber", "catalogue": "catalog", "centre": "center", "cheque": "check", "defence": "defense",
    "enrolment": "enrollment", "fibre": "fiber", "fulfilment": "fulfillment", "grey": "gray",
    "instalment": "installment", "judgement": "judgment", "kilometre": "kilometer", "licence": "license",
    "litre": "liter", "metre": "meter", "offence": "offense", "practise": "practice", "pretence": "pretense",
    "programme": "program", "sceptical": "skeptical", "sulphur": "sulfur", "theatre": "theater", "tonne": "ton",
    "tyre": "tire",
}
# Not plurals, or plurals a rule gets wrong.
_SINGULAR = {"analyses": "analysis", "bases": "basis", "crises": "crisis", "hypotheses": "hypothesis",
             "series": "series", "species": "species"}


def _us_word(word: str) -> str:
    """One lower-case word in US spelling."""
    if word in _WORDS:
        return _WORDS[word]
    if word.endswith("s") and word[:-1] in _WORDS:
        return _WORDS[word[:-1]] + "s"
    if (m := _ISE.match(word)) and m[1] + "ise" not in _KEEP_ISE:
        return f"{m[1]}iz{m[2]}"
    if word not in _SINGULAR and (m := _YSE.match(word)):
        return f"{m[1]}yz{m[2]}"
    if m := _OUR.match(word):
        return f"{m[1]}or{m[2]}"
    if m := _DOUBLED.match(word):
        return m[1] + m[2]
    return word


def _singular(word: str) -> str:
    if word in _SINGULAR:
        return _SINGULAR[word]
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith(("sses", "ches", "shes", "xes")):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def spelling_words(label: str) -> list[str]:
    """The words of a label in lower case, US spelling and singular."""
    return [_singular(_us_word(w.lower())) for w in _TOKEN.findall(_POSSESSIVE.sub("", str(label or "")))]


def spelling_key(label: str) -> str:
    return "".join(spelling_words(label))


def us_label(label: str) -> str:
    def swap(m: re.Match[str]) -> str:
        word = m[0]
        us = _us_word(word.lower())
        if us == word.lower():
            return word
        return us.upper() if word.isupper() and len(word) > 1 else us.capitalize() if word[0].isupper() else us
    return _TOKEN.sub(swap, str(label))


def is_singular(label: str) -> bool:
    words = _TOKEN.findall(_POSSESSIVE.sub("", str(label or "")))
    return all(_singular(w.lower()) == w.lower() for w in words)
