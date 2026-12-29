"""Conservative, dataset-independent question-to-evidence compatibility checks.

These rules preserve constraints explicitly present in a question. They do not
infer answers, replace semantic relevance, or load benchmark labels.
"""
from dataclasses import dataclass
import re

from .evidence import EvidenceUnit, explicitly_missing, matches_answer_shape
from .lexical import keywords

_CODE = re.compile(r"(?<![\w-])[A-Za-z]+-?\d+[A-Za-z]*(?![\w-])")
_WORD = re.compile(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*")
_YESNO = re.compile(r"^\s*(?:is|are|was|were|do|does|did|can|could|has|have|should|will|would)\b", re.I)

def codes(text: str) -> set[str]:
    return {x.casefold() for x in _CODE.findall(text.replace("_", " "))}

def _terms(text: str) -> set[str]:
    # Normalize common inflections for literal field/header matching.
    result = keywords(text)
    for word in list(result):
        if word.endswith("ed") and len(word) > 5:
            result.add(word[:-2])
        if word.endswith("ing") and len(word) > 6:
            result.add(word[:-3])
    return result

def prior_subject(prior: str) -> str:
    """Extract proper names/model codes as hints, not the prior requested field."""
    names = []
    for match in re.finditer(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+|\s+[A-Z]+-?\d+) *", prior):
        value = match.group().strip()
        if value.casefold() not in {"what","which","who","where","when","why","how","compare","and","the","does","is","are","in","for"}:
            names.append(value)
    # Preserve a model or method name if it is explicitly attached to a subject.
    model = re.search(r"\b([a-z][a-z-]+) model(?:'s)?\b", prior)
    if model and model[1].casefold() not in {"the","a","this","that","which","what","each","its"}:
        names.append(model[0].removesuffix("'s"))
    return " ".join(dict.fromkeys(names))[:140]

@dataclass(frozen=True)
class Question:
    current: str
    prior: str
    scope: str

    @classmethod
    def parse(cls, text: str):
        current, _, prior = text.partition("\nPrevious question for reference:")
        current, _, scope = current.partition("\nAnswer for the document ")
        if prior and "\nAnswer for the document " in prior:
            prior, _, scope = prior.partition("\nAnswer for the document ")
        return cls(current.strip(), prior.strip(), scope.strip())

    @property
    def subject(self) -> str:
        return prior_subject(self.prior)

    @property
    def ranking_query(self) -> str:
        return self.current + (f" Referenced subject: {self.subject}." if self.subject else "")

    @property
    def multiple(self) -> bool:
        current = re.sub(r"^\s*(?:and|also)\b", "", self.current, flags=re.I)
        return not self.scope and bool(re.search(r"\b(?:list|enumerate|summarize|what are|which are|and)\b", current, re.I))

    @property
    def yesno(self) -> bool:
        return bool(_YESNO.match(self.current))

    def requested_codes(self) -> set[str]:
        selected = codes(self.current + " " + self.subject)
        if self.scope:
            local = codes(self.scope)
            if local:
                selected = selected & local | {c for c in selected if c.startswith("fy")}
        return selected

    def focus(self, source: str) -> set[str]:
        # File-name/subject words help establish identity but shouldn't count as
        # proof of the requested field in a sentence.
        generic = {"maximum","minimum","total","expected","value","period","time","duration",
                   "listed","recorded","given","associated","according","request","question",
                   "current","normal","standard","device","unit","sensor","model","study",
                   "next","much","many","amount","exact","task","detail","specified"}
        names = _terms(source.replace("_"," ").replace(".pdf","")) | _terms(self.subject)
        return _terms(self.current) - names - generic - self.requested_codes()

# Unambiguous field names with common paraphrases. These are generic relation
# guards, not a lookup of facts or document-specific answers. If the question
# has no recognized relation, the extractive reader/judge handles it.
_RELATIONS = (
    (r"\b(?:hardware )?warrant(?:y|ies)\b", r"\b(?:warrant(?:y|ies)|guarantee\w*)\b"),
    (r"\breturn (?:period|window|policy|deadline|duration)s?\b", r"\b(?:return\w*|refund\w*)\b"),
    (r"\b(?:train(?:ing)? (?:time|duration)|time (?:to|for) train\w*)\b", r"\btrain\w*\b"),
    (r"\bcapital (?:spending|expenditure|budget|investment|cost)s?\b", r"\b(?:capital|capex)\b"),
    (r"\b(?:charg(?:e|ing) time|charg(?:e|ing) duration|time to (?:re)?charge)\b", r"\b(?:re)?charg\w*\b"),
    (r"\b(?:transmission|wireless|communication|operating|detection) range\b", r"\b(?:range|distance|reach)\b"),
    (r"\b(?:purchase price|parking fee|admission fee|subscription cost|selling price)\b", r"\b(?:price|fee|cost|charg\w*|pay\w*)\b"),
    (r"\b(?:compensation|reimbursement|payment|penalty|fine)\b", r"\b(?:compensation|reimburs\w*|payment|pay\w*|penalt\w*|fine)\b"),
    (r"\b(?:total capacity|storage capacity|tank capacity|volume capacity)\b", r"\b(?:capacity|volume|hold\w*|contain\w*|store\w*)\b"),
    (r"\b(?:mathematical measure|similarity measure|distance metric|evaluation metric)\b",
     r"\b(?:measure\w*|metric\w*|scor\w*|similarity|distance|correlation|coefficient|calculat\w*|comput\w*)\b"),
    (r"\b(?:cryptographic method|cryptographic algorithm|encryption algorithm|hashing algorithm)\b",
     r"\b(?:algorithm|method|cryptograph\w*|encrypt\w*|hash\w*|cipher|calculat\w*|comput\w*|generat\w*|using|uses|via)\b"),
)

_UNITS = (
    (r"seconds?|secs?|s", r"seconds?|secs?|s"),
    (r"minutes?|mins?|min", r"minutes?|mins?|min"),
    (r"hours?|hrs?|h", r"hours?|hrs?|h"),
    (r"days?|d", r"days?|d"),
    (r"weeks?|wks?", r"weeks?|wks?"),
    (r"months?|mos?", r"months?|mos?"),
    (r"years?|yrs?", r"years?|yrs?"),
    (r"met(?:re|er)s?|m", r"met(?:re|er)s?|m"),
    (r"kilomet(?:re|er)s?|km", r"kilomet(?:re|er)s?|km"),
    (r"lit(?:re|er)s?|l", r"lit(?:re|er)s?|L"),
    (r"grams?|g", r"grams?|g"),
    (r"kilograms?|kg", r"kilograms?|kg"),
    (r"percent(?:age)?|%", r"percent(?:age)?|%"),
)
def explicit_relation(question: str) -> bool:
    return any(re.search(pattern,question,re.I) for pattern,_ in _RELATIONS)

def duration_field(question: str) -> bool:
    return bool(re.search(r"\b(?:warranty periods?|return periods?|return windows?|training times?|charging times?|retention periods?|calibration intervals?)\b",question,re.I))

def requested_unit_reason(question: str, quote: str) -> str | None:
    """A requested unit is meaningful only next to a numeric value."""
    for ask, value in _UNITS:
        match = re.search(r"\b(in|per)\s+(?:" + ask + r")(?=\W|$)", question, re.I)
        if not match:
            continue
        if match[1].lower() == "per":
            found = re.search(r"(?:\bper\s+|/\s*)(?:" + value + r")(?=\W|$)", quote, re.I)
        else:
            found = re.search(r"\b\d+(?:[.,]\d+)*\s*(?:" + value + r")(?=\W|$)", quote, re.I)
        if not found:
            return "requested unit/rate absent"
    return None

def table_cell(question: Question, unit: EvidenceUnit) -> tuple[str | None, str | None]:
    """Return (unique requested cell, rejection reason). Rows without an exact
    identifier are left to the reader; a specified row/field cannot be swapped.
    """
    if not unit.context.startswith("Table columns:"):
        return None, None
    headers = [c.strip() for c in unit.context.removeprefix("Table columns:").split("|")]
    cells = [c.strip() for c in unit.quote.split("|")]
    if len(headers) != len(cells):
        return None, "table header/row mismatch"
    wanted = question.requested_codes()
    existing = codes(unit.quote)
    if wanted and not wanted <= existing:
        return None, "requested row identifier absent"
    if not wanted:
        return None, None
    # Unique non-key field with matching header tokens. Key cells are excluded
    # even if their header overlaps the question's subject description.
    key_cols = {i for i,c in enumerate(cells) if wanted & codes(c)}
    qwords = _terms(question.current)
    ranks = [(len(_terms(h) & qwords) / max(1,len(_terms(h))), i)
             for i,h in enumerate(headers) if i not in key_cols and _terms(h)]
    if not ranks:
        return None, "requested table column absent"
    ranks.sort(reverse=True)
    score, idx = ranks[0]
    if score < .50 or (len(ranks)>1 and ranks[1][0] == score):
        return None, "requested table column absent or ambiguous"
    cell = cells[idx]
    if not cell or cell.casefold() in {"n/a","na","none","unknown","not specified","-","—"}:
        return None, "requested table cell unreported"
    return cell, None

def compatibility(question: Question, unit: EvidenceUnit, source: str) -> tuple[str | None, str | None]:
    """Return (exact table cell if determinable, rejection reason)."""
    quote, q = unit.quote, question.current
    # Structured rows convey their relation through the column header, not
    # through prose words repeated in each cell.
    if unit.context.startswith("Table columns:"):
        cell, reason = table_cell(question,unit)
        if reason:
            return None, reason
        if cell is not None:
            if requested_unit_reason(q,cell):
                return None,"requested table cell unit absent"
            return cell,None
        # A broad table question still needs a model to read the row.
        return (None, None) if matches_answer_shape(q,quote) else (None,"requested value shape absent")
    if not question.yesno:
        if explicitly_missing(quote, q):
            return None, "explicitly unreported fact"
        # A statement excluding a requested attribute isn't its value.
        if not re.search(r"\b(?:compare|difference|contrast|rather than)\b", q, re.I):
            excluded = re.split(r"\brather than\b", quote, maxsplit=1, flags=re.I)
            if len(excluded) > 1 and (_terms(excluded[1]) & question.focus(source)):
                return None, "requested field explicitly excluded"
        if re.search(r"\bactual\b", q, re.I) and re.search(r"\b(?:budget|planned|projected|forecast|target|estimated)\b", quote, re.I):
            if not re.search(r"\bactual\b[^.!?]*\d", quote, re.I):
                return None, "planned/estimated value is not actual"
        if re.search(r"\b(?:next|upcoming|future)\b", q, re.I) and re.search(r"\b(?:date|scheduled|deadline|inspection)\b", q, re.I):
            if not re.search(r"\b(?:next|upcoming|scheduled|planned|due|will|future)\b", quote, re.I):
                return None, "future event qualifier absent"
        # Exact named directional locations are not interchangeable.
        direction = re.search(r"\b(?:North|South|East|West|Northern|Southern|Eastern|Western) [A-Z][a-z]+\b",q)
        if direction and direction[0].casefold() not in (quote+" "+unit.context).casefold():
            return None,"requested directional location absent"
        # An explicitly named evaluation metric is a qualifier, not just
        # any nearby number. This also handles unseen all-caps metric names.
        metric = re.search(r"\b([A-Z]{2,})\s+(?:score|metric|rate)\b",q)
        if metric and not re.search(r"(?<!\w)"+re.escape(metric[1])+r"(?!\w)",quote,re.I):
            return None,"requested named metric absent"
        reason = requested_unit_reason(q,quote)
        if reason:
            return None, reason
        for pattern, support in _RELATIONS:
            if re.search(pattern,q,re.I) and not re.search(support,quote,re.I):
                return None, "requested relation absent"
        # Distinguish model families explicitly named in the question.
        model = re.search(r"\b([a-z][a-z-]+) model(?:'s)?\b", q, re.I)
        if model and model[1].casefold() not in {"the","a","this","that","which","what","each","its","for","of","language"}:
            if model[1].casefold() not in quote.casefold() and model[1].casefold() not in unit.context.casefold():
                return None, "requested model family absent"
    if not matches_answer_shape(q,quote):
        return None, "requested value shape absent"
    if duration_field(q) and not question.yesno and not matches_answer_shape("How long?",quote):
        return None, "requested duration absent"
    wanted = question.requested_codes()
    if wanted and not wanted <= codes(quote + " " + unit.context + " " + source):
        return None, "requested entity/year identifier absent"
    # Explicit years (FY2025 etc.) should be grounded in the selected
    # proposition, not merely the title of a differently dated report.
    fiscal = {c for c in wanted if c.startswith("fy")}
    if fiscal and not fiscal <= codes(quote):
        return None, "requested fiscal period absent"
    return None, None
