"""
Independent grounding check for every "exact_quote" the LLM claims is verbatim.

Why this exists: asking an LLM for a verbatim quote does not make the quote
verbatim. Models routinely tighten grammar, drop filler words, or merge two
nearby sentences while still presenting the result as an exact quote. Since
this schema's entire trust model depends on quotes being real, we verify each
one against the actual transcript text in plain Python — no second LLM call,
no ambiguity, just a string check. This is the difference between "the prompt
asked it not to hallucinate" and "the system cannot present an unverified
quote as verified."
"""

import difflib
import re
from dataclasses import dataclass

from schema import ClientIntelligenceReport


def _normalize(text: str) -> str:
    """Lowercase and collapse whitespace so verification isn't defeated by
    trivial formatting differences (extra spaces, line breaks, curly quotes)."""
    text = text.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", text).strip().lower()


@dataclass
class VerificationResult:
    verified: bool
    note: str


def verify_quote(quote: str, transcript: str, fuzzy_threshold: float = 0.85) -> VerificationResult:
    """Check whether `quote` genuinely appears in `transcript`.

    Two passes:
    1. Exact substring match after normalization (handles whitespace/quote-char
       differences only — nothing else).
    2. If that fails, a fuzzy check using the longest common contiguous match.
       If the model's quote is mostly-but-not-perfectly verbatim (e.g. it
       dropped one word), this flags it as "verified with edits" rather than
       silently passing or silently failing. If the overlap is too low, it's
       flagged as unverified — a strong signal the quote may be fabricated or
       is a paraphrase misrepresented as a direct quote.
    """
    if not quote or not quote.strip():
        return VerificationResult(False, "Empty quote.")

    norm_quote = _normalize(quote)
    norm_transcript = _normalize(transcript)

    if norm_quote in norm_transcript:
        return VerificationResult(True, "Exact match found in transcript.")

    matcher = difflib.SequenceMatcher(None, norm_transcript, norm_quote)
    match = matcher.find_longest_match(0, len(norm_transcript), 0, len(norm_quote))
    coverage = match.size / max(len(norm_quote), 1)

    if coverage >= fuzzy_threshold:
        return VerificationResult(
            True,
            f"Close match found ({coverage:.0%} overlap) — may include minor wording edits.",
        )

    return VerificationResult(
        False,
        f"Could not verify against transcript (best overlap only {coverage:.0%}). "
        "Treat this citation as unconfirmed until a human checks the source.",
    )


def verify_report_citations(report: ClientIntelligenceReport, transcript: str) -> ClientIntelligenceReport:
    """Mutate each citation on the report in-place with a verified flag + note.

    Returns the same report object for convenient chaining, e.g.:
        report = verify_report_citations(analyze_transcript(transcript), transcript)
    """
    for citation in report.evidence_citations:
        result = verify_quote(citation.exact_quote, transcript)
        citation.verified = result.verified
        citation.verification_note = result.note
    return report


def verification_summary(report: ClientIntelligenceReport) -> dict:
    """Small rollup used by the dashboard to show '4/5 citations verified' etc."""
    total = len(report.evidence_citations)
    verified = sum(1 for c in report.evidence_citations if c.verified)
    return {"total": total, "verified": verified, "unverified": total - verified}