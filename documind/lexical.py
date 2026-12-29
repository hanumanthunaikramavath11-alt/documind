"""Shared lexical features for BM25 and deterministic offline evidence checks."""
import re

STOP = set("""a an the and or but is are was were be been being to of in on at by
for from as with it its that this these those which what who whom when where why
how do does did can could would should will shall may might has have had about
please tell me give list explain compare versus vs between each both documents
document pdf according page information many much answer question than per
also their there not no""".split())


def tokens(text: str) -> list[str]:
    return re.findall(r"[\w]+(?:[.-][\w]+)*", text.casefold())


def stem(word: str) -> str:
    # Conservative suffix normalization; deliberately not a full linguistic stemmer.
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def keywords(text: str) -> set[str]:
    return {stem(w) for w in tokens(text) if w not in STOP and len(w) > 1}


def coverage(question: str, text: str) -> float:
    q = keywords(question)
    return len(q & keywords(text)) / max(1, len(q))


_CARDINALS = {word: str(value) for value, word in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
# Match a contiguous number-word phrase; retain compound numbers unchanged
# rather than accidentally treating "one hundred" or "twenty-one" as 1.
_NUMBER_WORDS = "|".join([*_CARDINALS, "hundred", "thousand", "million", "billion"])
_CARDINAL = re.compile(r"(?<!\w)(?:" + _NUMBER_WORDS + r")(?:[ -]+(?:" +
                       _NUMBER_WORDS + r"))*(?!\w)", re.I)

def normalize_numeric_words(text: str) -> str:
    """Normalize simple spelled numbers, without altering the original citation."""
    text = _CARDINAL.sub(lambda m: _CARDINALS.get(m.group(0).lower(), m.group(0)), text)
    return re.sub(r"(?<=\d)-(?=[A-Za-z])", " ", text)


def numbers(text: str) -> set[str]:
    """Numeric values and common alphanumeric technical codes (IP68, AES256).
    
    Single-letter product IDs such as B4 are not treated as numeric values.
    Entity identity is checked by entailment instead.
    """
    # Keep unsupported compound number phrases opaque rather than silently
    # dropping them from the guard. Do not attempt arbitrary unit conversion.
    compounds = {"word:" + re.sub(r"[ -]+", "-", m.group(0).casefold())
                 for m in _CARDINAL.finditer(text) if m.group(0).casefold() not in _CARDINALS}
    text = normalize_numeric_words(text)
    result = set(re.findall(r"(?<!\w)[+-]?\d+(?:[.,]\d+)*(?:%|\b)", text))
    result.update(re.findall(r"\b[A-Za-z]{2,}\d+[A-Za-z]*\b", text))
    return {value.casefold() for value in result} | compounds


def sentences(text: str) -> list[str]:
    # Keep substrings verbatim, including table rows and paragraph breaks.
    from .evidence import evidence_units
    return [unit.quote for unit in evidence_units(text)]
