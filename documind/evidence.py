"""Page-local evidence units, preserving literal quotes and table column semantics.

Do not change index format: these units are derived from retrieved chunk text at
query time. Context is for selection only; the returned quote remains verbatim.
"""
import re
from dataclasses import dataclass

@dataclass(frozen=True)
class EvidenceUnit:
    quote: str
    context: str = ""

def _plain(text: str) -> str:
    return " ".join(text.split())

def _prose(text: str):
    # Paragraph boundaries are strong; a single newline inside a PDF paragraph
    # is generally a visual line break, not a sentence boundary.
    for paragraph in re.split(r"\n\s*\n", text):
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'“])", _plain(paragraph)):
            if len(sentence) >= 12:
                yield sentence

def evidence_units(text: str) -> list[EvidenceUnit]:
    # Serialized tables are appended by the existing PDF extractor. Duplicate
    # layout-flattened table lines have no column semantics; prefer actual rows.
    parts = re.split(r"(?:^|\n)Table:\s*\n", text)
    table_units, duplicate_rows = [], set()
    for table in parts[1:]:
        rows = [_plain(row) for row in table.splitlines() if "|" in row]
        if len(rows) < 2:
            continue
        header = rows[0]
        width = len(header.split("|"))
        duplicate_rows.add(_plain(header.replace("|", " ")))
        for row in rows[1:]:
            if len(row.split("|")) == width:
                duplicate_rows.add(_plain(row.replace("|", " ")))
                table_units.append(EvidenceUnit(row, "Table columns: " + header))
    units = []
    heading = ""
    previous = ""
    for paragraph in re.split(r"\n\s*\n", parts[0]):
        value = _plain(paragraph)
        if not value or value in duplicate_rows:
            continue
        # Standalone titles or short headings should not be answers. Retain
        # context for abbreviated statements, but do not cite title text alone.
        if not re.search(r"[.!?]$", value) and len(value.split()) <= 9 and (
                "|" in value or not re.search(r"\d", value) and len(value.split()) <= 5):
            if not re.search(r"\b\d+\s*/\s*\d+\b", value):
                heading = value if not heading else heading + " / " + value
                heading = heading[-240:]
            continue
        for quote in _prose(paragraph):
            context = heading
            # A nearby complete sentence can establish the subject of "it",
            # "the device", or other locally referenced entities.
            if previous and re.match(r"^(?:it|they|this|that|these|those|the (?:device|unit|staff member|model|system))\b", quote, re.I):
                context = (context + " | Preceding sentence: " + previous[-350:]).strip(" |")
            units.append(EvidenceUnit(quote, context))
            previous = quote
    return list(dict.fromkeys(units + table_units))

def explicitly_missing(quote: str, question: str) -> bool:
    """A disclosed absence of the requested information is refusal, not a fact answer.

    Preserve negative answers to yes/no questions. This is deliberately narrow;
    ordinary negative factual statements must not be suppressed.
    """
    if (re.match(r"^\s*(?:is|are|was|were|do|does|did|can|could|has|have|should|will|would)\b", question, re.I)
            or re.search(r"\b(?:not|never|missing|excluded|unavailable|unsupported|absent)\b", question, re.I)):
        return False
    return bool(re.search(
        r"\b(?:does not|do not|did not|is not|are not|was not|were not|has not|have not)\s+"
        r"(?:define|prescribe|specify|state|list|report|provide|include|measure|test|compare|disclose|record|publish|"
        r"available|specified|defined|reported|disclosed|measured|recorded|provided|known)\b"
        r"|\b(?:not specified|not disclosed|not reported|not available|no data|no information)\b", quote, re.I))

_DURATION_QUERY = re.compile(
    r"^(?:how (?:long|soon|often|frequently)\b)|"
    r"\b(?:duration|runtime|run time|training time|return period|warranty period|retention period|"
    r"return window|calibration interval|acknowledg(?:e)?ment deadline)\b", re.I)
_DURATION_VALUE = re.compile(
    r"\b(?:\d+(?:\.\d+)?|zero|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|half)"
    r"(?:[ -]+(?:working|business|calendar))?[ -]+"
    r"(?:seconds?|minutes?|hours?|days?|weeks?|months?|years?|s|ms|min|hrs?|h)\b"
    r"|\b(?:indefinitely|unlimited|permanently|no time limit)\b", re.I)

def expects_quantity(question: str) -> bool:
    return bool(_DURATION_QUERY.search(question) or re.match(
        r"^how (?:many|much|far|heavy)\b", question.strip(), re.I))

def matches_answer_shape(question: str, quote: str) -> bool:
    """Reject value-free snippets for explicit duration/count questions.

    This is a narrow structural guard, not a semantic answerability classifier.
    It avoids discarding dates, names, descriptions and yes/no answers.
    """
    question = question.strip()
    # A question explicitly asking for a rate per time unit should not be
    # answered by an unrelated capacity, duration, or count.
    rate = re.search(r"\bper\s+(second|minute|hour|day|week|month|year)s?\b", question, re.I)
    if rate and expects_quantity(question):
        unit = rate.group(1).lower()
        abbrev = {"second":"s","minute":"min","hour":"h","day":"d",
                  "week":"wk","month":"mo","year":"yr"}[unit]
        if not re.search(r"\b(?:per\s+|/\s*)(?:" + unit + r"s?|" + abbrev + r")\b", quote, re.I) and not re.search(
                r"/\s*(?:" + unit + r"s?|" + abbrev + r")\b", quote, re.I):
            return False
    if _DURATION_QUERY.search(question) and not re.match(
            r"^(?:does|do|did|is|are|can|could|should|has|have|will)\b", question, re.I):
        # A duration question may have an explicit date or named time boundary
        # rather than a number (e.g. "until the end of the shift").
        return bool(_DURATION_VALUE.search(quote) or re.search(
            r"\b(?:daily|weekly|monthly|yearly|annually|quarterly|hourly|immediately|"
            r"until\s+\w+|at\s+\d{1,2}:\d{2}|no (?:fixed )?(?:limit|deadline))\b",
            quote, re.I))
    if re.match(r"^how (?:many|much|far|heavy)\b", question, re.I):
        from .lexical import numbers
        return bool(numbers(quote) or re.search(r"\b(?:none|unlimited|no limit|all|every)\b",quote,re.I))
    return True
