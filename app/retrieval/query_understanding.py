"""Query understanding, conversational follow-up resolution, and safe query expansion."""

import re
from typing import Optional

from app.models import ChatMessageRecord

EXACT_PRESERVE_RE = re.compile(
    r"\b(?:ERR_[A-Z0-9_]+|Ref-\d+-\d+|\d+\.\d+|\d{1,3}(?:,\d{3})+|\d+\s*(?:knots|km/h|m/s|mAh|Volts?|V|meters|metres|6S)|RTK-GPS)\b",
    re.I,
)

TECHNICAL_SYNONYMS: list[tuple[re.Pattern, list[str]]] = [
    (
        re.compile(r"\b(battery|lipo|rth|return[- ]to[- ]home|voltage|cutoff|auto[- ]land|cell|mah|6s|stage\s*[123])\b", re.I),
        [
            "6S LiPo battery voltage cutoff Stage 1 warning Stage 2 forced emergency RTH Stage 3 critical auto-land",
            "dual 22,000 mAh 6S LiPo smart batteries cell voltage threshold",
        ],
    ),
    (
        re.compile(r"\b(led|blink|flash|red|amber|green|imu|magnetometer|compass|calibrat|rtk|arm|err_imu)\b", re.I),
        [
            "flight controller diagnostic LED blink codes RTK-GPS solid green ERR_IMU_MAG_07",
            "magnetometer calibration fault compass interference lockout 15 meters steel structures 6-axis calibration",
        ],
    ),
    (
        re.compile(r"\b(wind|gust|weather|envelope|operating|environment|knots|km/h|m/s|abort)\b", re.I),
        [
            "environmental operating envelope maximum sustained wind speed limits knots km/h m/s",
            "certified flight wind speed gusts abort operations",
        ],
    ),
]


def classify_intent(query: str) -> str:
    low = query.lower()
    if re.search(r"\berr_[a-z0-9_]+\b", low) or "error code" in low or "fault" in low or "blink" in low or "led" in low:
        return "error_code_or_diagnostic"
    if re.search(r"\b(compare|difference|versus|vs\.?|between)\b", low):
        return "comparison"
    if re.search(r"\b(summarize|summary|overview|chapters)\b", low):
        return "summary"
    if re.search(r"\b(section\s+\d|module\s+\d|clause\s+\d|which page|what page|page\s+\d+)\b", low):
        return "section_or_page_lookup"
    if re.search(r"\b(how to|procedure|steps|what should|checklist|calibrate|abort|do next)\b", low):
        return "procedural"
    if re.search(r"\b(what|at what|how much|how many|maximum|minimum|threshold|limit|voltage|wind|speed|capacity)\b", low):
        return "numerical_or_factual"
    return "factual"


def extract_explicit_targets(query: str) -> dict:
    """Detect explicit page/section/module references without altering query tokens."""
    page_match = re.search(r"\b(?:on\s+)?page\s+(\d+)\b", query, re.I)
    sec_match = re.search(r"\bsection\s+(\d+(?:\.\d+)*)\b", query, re.I)
    mod_match = re.search(r"\bmodule\s+(\d+(?:\.\d+)?)\b", query, re.I)
    return {
        "page_number": int(page_match.group(1)) if page_match else None,
        "section": sec_match.group(1) if sec_match else None,
        "module": int(float(mod_match.group(1))) if mod_match else None,
    }


def resolve_follow_up_query(question: str, history: list[ChatMessageRecord]) -> tuple[str, bool]:
    """Resolve conversational pronouns/follow-ups using prior session turns (never inventing facts)."""
    if not history:
        return question, False

    low = question.lower().strip()
    is_followup = bool(
        re.search(
            r"\b(that|this|it|they|those|these|stage\s*[123]|first|second|third|next|which page|same|simple terms|simpler|what about)\b",
            low,
        )
    ) or len(question.split()) <= 7

    if not is_followup:
        return question, False

    recent_context_tokens: list[str] = []
    # Collect recent user topics + cited sections/pages from last 4 messages
    for msg in history[-4:]:
        if msg.role == "user":
            recent_context_tokens.append(msg.content)
        elif msg.role == "assistant" and msg.citations:
            cites = ", ".join(
                f"Page {c.page}" + (f" Section {c.section}" if c.section else "")
                for c in msg.citations[:2]
            )
            if cites:
                recent_context_tokens.append(cites)

    if not recent_context_tokens:
        return question, False

    # Keep the original question primary and append concise topic anchor for retrieval only
    anchor = " | ".join(recent_context_tokens[-2:])
    resolved = f"{question} (context: {anchor})"
    return resolved, True


def expand_queries(query: str, max_variants: int = 3) -> list[str]:
    """Generate safe alternative queries while ALWAYS keeping original query first and preserving codes/numbers."""
    preserved = [m.group(0) for m in EXACT_PRESERVE_RE.finditer(query)]
    variants: list[str] = [query]

    for pattern, expansions in TECHNICAL_SYNONYMS:
        if pattern.search(query):
            for exp in expansions:
                candidate = exp
                # Ensure any exact numeric/code tokens from the original query stay intact
                missing = [tok for tok in preserved if tok.lower() not in candidate.lower()]
                if missing:
                    candidate = f"{candidate} {' '.join(missing)}"
                if candidate not in variants:
                    variants.append(candidate)
                if len(variants) >= max_variants + 1:
                    return variants

    return variants


def understand_query(question: str, history: Optional[list[ChatMessageRecord]] = None) -> dict:
    """Analyze query intent, resolve follow-ups, detect explicit targets, and build expanded queries."""
    effective_query, is_followup = resolve_follow_up_query(question, history or [])
    intent = classify_intent(question)
    if is_followup and intent == "factual":
        intent = "follow_up"
    targets = extract_explicit_targets(effective_query)
    expanded = expand_queries(effective_query)
    return {
        "original_query": question,
        "effective_query": effective_query,
        "is_followup": is_followup,
        "intent": intent,
        "targets": targets,
        "expanded_queries": expanded,
    }

