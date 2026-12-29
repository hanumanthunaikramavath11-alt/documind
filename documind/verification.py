"""Fail-closed evidence validation, numeric consistency and contextual NLI."""
import re
from dataclasses import replace

from .config import Settings
from .lexical import coverage, keywords, normalize_numeric_words, numbers, sentences
from .models import Entailment, ModelUnavailable
from .types import Citation, Claim, Evidence, Hit, VerifiedClaim


def compact(text: str) -> str:
    return " ".join(text.split())


def locate_quote(passage: str, quote: str) -> tuple[int, int] | None:
    """Find exact text, allowing whitespace normalization only; preserve original offsets."""
    quote = quote.strip()
    short_row = (5 <= len(quote) < 12 and "|" in quote and
                 all(cell.strip() for cell in quote.split("|")))
    if not quote or (len(quote) < 12 and not short_row):
        return None
    pieces = quote.split()
    pattern = r"\s+".join(re.escape(piece) for piece in pieces)
    # Short structured rows are valid only as whole serialized lines. Never
    # accept an arbitrary short fragment inside another row or longer word.
    if short_row:
        pattern = r"(?m)^" + r"[ \t]+".join(re.escape(piece) for piece in pieces) + r"(?=[ \t]*$)"
    match = re.search(pattern, passage)
    return (match.start(), match.end()) if match else None


def heading_text(citation: Citation) -> str:
    """Return an explicit in-chunk title line, if one precedes the quote."""
    heading = citation.passage.splitlines()[0].strip()
    return heading if " | " in heading and "\n" in citation.passage and citation.start >= len(heading) else ""


def quote_alignment(claim: str, citation: Citation) -> float:
    """Exclude entity/title terms already present in an explicit source heading."""
    claim_words = keywords(normalize_numeric_words(claim))
    quote_words = keywords(normalize_numeric_words(citation.quote))
    heading_words = keywords(normalize_numeric_words(heading_text(citation)))
    content = claim_words - heading_words or claim_words
    return len(content & quote_words) / max(1, len(content))


def local_context(citation: Citation) -> str:
    """Bounded preceding text from the same indexed chunk, ending at its exact quote.

    Previous text can name the entity or define a pronoun. Do not cross page or
    document boundaries, and do not include later unrelated facts.
    """
    prefix = citation.passage[:citation.start]
    # Keep the quote intact; constrain the preceding context to limit truncation.
    words = prefix.split()
    if len(words) > 120:
        prefix = " ".join(words[-120:]) + " "
    return prefix + citation.quote


def numeric_relation_conflict(claim: str, citation: Citation) -> bool:
    """Spot a competing field with a stronger lexical match and conflicting value.

    NLI can mistake adjacent technical labels (e.g. recovery time vs recovery
    point objective) for synonyms. Only flag a conflict when another exact
    sentence in the same chunk matches more of the claim's nonnumeric terms.
    This is conservative and does not claim to resolve arbitrary contradictions.
    """
    required = numbers(claim)
    if not required:
        return False
    def topic(text: str) -> set[str]:
        return keywords(normalize_numeric_words(text)) - numbers(text)
    desired = topic(claim) - topic(heading_text(citation))
    if not desired:
        return False
    def match(text: str) -> float:
        return len(desired & topic(text)) / len(desired)
    selected = match(citation.quote)
    for sentence in sentences(citation.passage):
        if compact(sentence) == compact(citation.quote):
            continue
        alternative_numbers = numbers(sentence)
        alternative = match(sentence)
        if (alternative_numbers and not required <= alternative_numbers
                and alternative >= 0.65 and alternative >= selected + 0.15):
            return True
    return False


class Verifier:
    def __init__(self, settings: Settings, entailment: Entailment):
        self.settings, self.entailment = settings, entailment

    def verify(self, claim: Claim, hits: list[Hit]) -> VerifiedClaim:
        pool = {h.chunk.id: h.chunk for h in hits}
        citations = []
        for evidence in claim.evidence:
            chunk = pool.get(evidence.chunk_id)
            if not chunk:
                return VerifiedClaim(claim.text, "unsupported", "Unknown or unretrieved source ID", [])
            span = locate_quote(chunk.text, evidence.quote)
            if span is None:
                return VerifiedClaim(claim.text, "unsupported", "Quote not found verbatim in source", [])
            start, end = span
            citations.append(Citation(chunk.id, chunk.document_id, chunk.document_name, chunk.page,
                                      chunk.text[start:end], chunk.text, start, end))
        if not citations:
            return VerifiedClaim(claim.text, "unsupported", "No source evidence supplied", [])
        # Never combine numbers distributed across different citations.
        claim_numbers = numbers(claim.text)
        candidates = [c for c in citations if claim_numbers <= numbers(c.quote)]
        if not candidates:
            return VerifiedClaim(claim.text, "unsupported", "Claim contains a number absent from evidence", citations)
        if claim.text.rstrip().endswith("?"):
            return VerifiedClaim(claim.text, "unsupported", "Generated question is not a factual claim", citations)
        for c in candidates:
            if compact(claim.text) == compact(c.quote):
                return VerifiedClaim(claim.text, "supported", "Exact source quotation", [c], 1.0)
        candidates = [c for c in candidates if not numeric_relation_conflict(claim.text, c)]
        if not candidates:
            return VerifiedClaim(claim.text, "unsupported",
                                 "A more precise source sentence has a conflicting numeric value", citations)
        best = 0.0
        try:
            for c in candidates:
                direct = self.entailment.score(c.quote, claim.text)
                best = max(best, direct)
                if direct >= self.settings.entailment_threshold:
                    return VerifiedClaim(claim.text, "supported", "NLI entailment above configured threshold", [c], direct)
                if self.settings.profile != "standard":
                    continue
                # Context may supply identity but never supply missing numeric values.
                # Require direct lexical alignment to the selected quote.
                overlap = quote_alignment(claim.text, c)
                context = local_context(c)
                if overlap < max(0.5, self.settings.lexical_threshold) or compact(context) == compact(c.quote):
                    continue
                # Favor a heading-only context when present. This avoids blending unrelated
                # facts into a numeric claim and keeps pronoun/entity resolution local.
                heading = heading_text(c)
                premises = []
                if heading:
                    premises.append(heading + "\n" + c.quote)
                premises.append(context)
                for premise in dict.fromkeys(premises):
                    contextual = self.entailment.score(premise, claim.text)
                    best = max(best, contextual)
                    if contextual >= self.settings.entailment_threshold:
                        return VerifiedClaim(claim.text, "supported",
                                             "NLI entailment with same-chunk context", [c], contextual)
        except ModelUnavailable:
            return VerifiedClaim(claim.text, "unsupported", "NLI verifier unavailable; paraphrase withheld", citations)
        return VerifiedClaim(claim.text, "unsupported", "Evidence does not sufficiently entail claim", citations, best)

    def repair_citation(self, claim: Claim, result: VerifiedClaim, hits: list[Hit]) -> VerifiedClaim | None:
        """Reselect an exact sentence only within an already validated cited chunk.

        This is not retrieval expansion: fabricated quotes/IDs, missing evidence,
        questions and unverifiable new facts remain rejected.
        """
        if (self.settings.profile != "standard" or not result.citations
                or claim.text.rstrip().endswith("?")
                or result.reason not in {"Claim contains a number absent from evidence",
                                         "Evidence does not sufficiently entail claim"}):
            return None
        candidates = []
        desired = normalize_numeric_words(claim.text)
        required = numbers(claim.text)
        for citation in result.citations:
            for quote in sentences(citation.passage):
                if quote == citation.quote or not required <= numbers(quote):
                    continue
                score = coverage(desired, normalize_numeric_words(quote))
                if score >= max(0.5, self.settings.lexical_threshold):
                    candidates.append((score, citation.chunk_id, quote))
        for _, chunk_id, quote in sorted(set(candidates), reverse=True)[:4]:
            repaired = self.verify(Claim(claim.text, [Evidence(chunk_id, quote)]), hits)
            if repaired.status == "supported":
                return replace(repaired, reason="Corrected same-chunk citation; " + repaired.reason)
        return None
