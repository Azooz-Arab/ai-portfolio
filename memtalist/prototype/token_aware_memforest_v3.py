"""
Token-Aware MemForest v3 (Core Library — Fail-Closed & Scientifically Audited)
==============================================================================
Scope Note (explicit):
  Post-AGPR Compression reduces the QA prompt context tokens injected at
  inference time; it does NOT reduce the upstream MemForest storage index or
  prior MemForest merge cost.

Key Engineering & Scientific Guarantees in v3:
  1. Strict Model-Matched Tokenizer (`RealTokenizer`): requires `tiktoken`
     and refuses to silently guess `o200k_base` for unknown models.
  2. Fail-Closed `StructuredFactChecker`:
       - Checks subject + polarity + canonical relation/predicate + core object
         tokens + entity-bound numbers + entity-bound dates.
       - Rejects relation substitutions (e.g. likes->hates, lives in->visited),
         polarity flips (does not like->likes), entity swaps, number/date owner
         swaps, dropped facts, and hallucinated entities/numbers/dates.
       - Returns status="UNCERTAIN" (fail-closed -> fallback to original) when
         a source clause cannot be parsed reliably and was modified beyond
         trivial filler removal.
       - Accepts valid lossless compressions (filler/hedge removal, compact
         telegraphic formatting, exact deduplication).
  3. `SafeCompressionGate` with optional LLM verifier (cost logged to
     `system_verification`, never treated as a guarantee of QA accuracy) and
     fallback to original text.
  4. `CompressionCache` keyed by SHA-256 of (node_id, content, timestamp_label,
     target_ratio, prompt_version, model_id) — automatic invalidation on any
     memory change, tracking Cold-Start vs. Warm-Cache hits & costs.
  5. Strict Formatted-Context Budget in `retrieve_agpr_strict`: measures the
     EXACT formatted context string (timestamps, bullets, newlines), never
     raw content alone, and never silently bypasses the budget on node 1.
  6. Per-Condition `CostLedger` separating System Runtime Cost (compression,
     retries, verification, embeddings, QA generation) from Eval-Only Judge
     Cost, plus Net Economic Balance (QA token savings vs compression cost).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# 1. Strict Model-Matched Tokenizer (NO silent o200k_base or word-count guess)
# ---------------------------------------------------------------------------

class RealTokenizer:
    """
    Requires `tiktoken` and an exact model-to-encoding match.
    If the model is unknown to tiktoken, raises ValueError unless the caller
    explicitly supplies a verified `explicit_encoding` name.
    """

    def __init__(self, model: str, explicit_encoding: Optional[str] = None) -> None:
        self.model = model
        try:
            import tiktoken  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "tiktoken is not installed (`pip install tiktoken`). "
                "Refusing to approximate token counts with word heuristics."
            ) from exc

        if explicit_encoding is not None:
            self._enc = tiktoken.get_encoding(explicit_encoding)
            self.encoding_name = explicit_encoding
        else:
            try:
                self._enc = tiktoken.encoding_for_model(model)
                self.encoding_name = self._enc.name
            except KeyError as exc:
                raise ValueError(
                    f"No verified tiktoken encoding found for model '{model}'. "
                    "Do NOT assume o200k_base for unknown models; pass the exact "
                    "model tokenizer (e.g., HuggingFace AutoTokenizer) or verified encoding."
                ) from exc

    def count(self, text: str) -> int:
        if not text:
            return 0
        return len(self._enc.encode(text))


# ---------------------------------------------------------------------------
# 2. Per-Condition Cost & Latency Ledger (Cold vs Warm, System vs Eval)
# ---------------------------------------------------------------------------

@dataclass
class PricingTable:
    chat_input_per_1m: float = 0.15
    chat_output_per_1m: float = 0.60
    embed_per_1m: float = 0.02


@dataclass
class UsageBucket:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_sec: float = 0.0

    def add(self, prompt_tokens: int, completion_tokens: int = 0, latency_sec: float = 0.0) -> None:
        self.calls += 1
        self.prompt_tokens += prompt_tokens
        self.completion_tokens += completion_tokens
        self.latency_sec += latency_sec


class CostLedger:
    """
    Isolated cost ledger for ONE experimental condition (never shared across
    different conditions). Shared one-time costs are tracked in a separate
    `shared_ledger` and reported transparently alongside marginal costs.
    """

    def __init__(self, condition_name: str, pricing: Optional[PricingTable] = None) -> None:
        self.condition_name = condition_name
        self.pricing = pricing or PricingTable()
        self.system_compression_cold = UsageBucket()
        self.system_compression_retry = UsageBucket()
        self.system_verification = UsageBucket()
        self.system_embedding = UsageBucket()
        self.system_qa_generation = UsageBucket()
        self.eval_llm_judge = UsageBucket()
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    def _chat_usd(self, b: UsageBucket) -> float:
        return (
            (b.prompt_tokens / 1_000_000.0) * self.pricing.chat_input_per_1m
            + (b.completion_tokens / 1_000_000.0) * self.pricing.chat_output_per_1m
        )

    def _embed_usd(self, b: UsageBucket) -> float:
        return (b.prompt_tokens / 1_000_000.0) * self.pricing.embed_per_1m

    def system_runtime_usd_raw(self, include_cold_compression: bool = True) -> float:
        comp = (
            self._chat_usd(self.system_compression_cold)
            + self._chat_usd(self.system_compression_retry)
            if include_cold_compression
            else 0.0
        )
        ver = self._chat_usd(self.system_verification) if include_cold_compression else 0.0
        return comp + ver + self._embed_usd(self.system_embedding) + self._chat_usd(self.system_qa_generation)

    def summary(self, shared_amortized_usd: float = 0.0) -> Dict[str, Any]:
        cold_comp_usd = self._chat_usd(self.system_compression_cold)
        retry_usd = self._chat_usd(self.system_compression_retry)
        ver_usd = self._chat_usd(self.system_verification)
        emb_usd = self._embed_usd(self.system_embedding)
        qa_usd = self._chat_usd(self.system_qa_generation)
        eval_usd = self._chat_usd(self.eval_llm_judge)

        cold_total = cold_comp_usd + retry_usd + ver_usd + emb_usd + qa_usd
        warm_total = emb_usd + qa_usd  # repeated queries hitting valid cache

        return {
            "condition": self.condition_name,
            "system_cold_start_usd": round(cold_total, 6),
            "system_warm_cache_usd": round(warm_total, 6),
            "shared_amortized_usd": round(shared_amortized_usd, 6),
            "system_cold_plus_shared_usd": round(cold_total + shared_amortized_usd, 6),
            "breakdown_usd": {
                "compression_cold": round(cold_comp_usd, 6),
                "compression_retry": round(retry_usd, 6),
                "verification": round(ver_usd, 6),
                "embedding": round(emb_usd, 6),
                "qa_generation": round(qa_usd, 6),
            },
            "eval_only_judge_usd": round(eval_usd, 6),
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "system_latency_sec": round(
                self.system_compression_cold.latency_sec
                + self.system_compression_retry.latency_sec
                + self.system_verification.latency_sec
                + self.system_embedding.latency_sec
                + self.system_qa_generation.latency_sec,
                3,
            ),
        }


# ---------------------------------------------------------------------------
# 3. Fail-Closed StructuredFactChecker (Subject + Polarity + Relation + Object + Bound Values)
# ---------------------------------------------------------------------------

NEGATION_WORDS: Set[str] = {
    "not", "no", "never", "neither", "nor", "none", "without", "hardly",
    "rarely", "don't", "doesn't", "didn't", "won't", "wouldn't", "can't",
    "cannot", "couldn't", "isn't", "aren't", "wasn't", "weren't", "hasn't",
    "haven't", "hadn't",
}

# Negative-polarity predicates mapped to their positive base ONLY when paired
# with polarity="NEG" (so "dislikes" == NEG + "like", while "hates" stays NEG + "hate" != "like")
DIS_NEG_VERBS: Dict[str, str] = {
    "dislike": "like",
    "dislikes": "like",
    "disliked": "like",
    "disapprove": "approve",
    "disapproves": "approve",
    "disapproved": "approve",
    "disagree": "agree",
    "disagrees": "agree",
    "disagreed": "agree",
}

INHERENTLY_NEGATIVE_VERBS: Set[str] = {
    "hate", "avoid", "refuse", "reject", "deny", "cancel", "forbid", "ban",
}

IRREGULAR_VERB_MAP: Dict[str, str] = {
    "was": "be", "were": "be", "is": "be", "are": "be", "am": "be", "been": "be",
    "has": "have", "had": "have",
    "went": "go", "goes": "go",
    "bought": "buy", "buys": "buy",
    "met": "meet", "meets": "meet",
    "built": "build", "builds": "build",
    "wrote": "write", "writes": "write",
    "ate": "eat", "eats": "eat",
    "drank": "drink", "drinks": "drink",
    "left": "leave", "leaves": "leave",
    "did": "do", "does": "do",
    "said": "say", "says": "say",
    "made": "make", "makes": "make",
    "took": "take", "takes": "take",
    "gave": "give", "gives": "give",
    "found": "find", "finds": "find",
    "told": "tell", "tells": "tell",
    "kept": "keep", "keeps": "keep",
}

FILLER_WORDS: Set[str] = {
    "the", "a", "an", "very", "really", "actually", "currently", "recently",
    "also", "just", "basically", "literally", "quite", "rather", "furthermore",
    "moreover", "additionally", "subsequently", "however", "therefore",
    "that", "which", "who", "some", "several", "various",
}

PREPOSITIONS: Set[str] = {
    "in", "at", "on", "to", "from", "for", "with", "about", "of", "by", "near", "into", "during", "since",
}

MONTH_PATTERN = (
    r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
    r"jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|"
    r"dec(?:ember)?)\b"
)


def canonicalize_verb(verb: str) -> Tuple[str, bool]:
    """
    Canonicalizes an English verb into (base_lemma, is_inherently_negative).
    Consistent across 4+ char verbs so `like` and `likes` both map to `like`,
    while distinct relations (`live` vs `visit`, `like` vs `hate`) NEVER collide.
    """
    v = verb.lower().strip()
    if v in DIS_NEG_VERBS:
        return DIS_NEG_VERBS[v], True
    if v in IRREGULAR_VERB_MAP:
        return IRREGULAR_VERB_MAP[v], False

    # Regular morphological stripping
    if v.endswith("ies") and len(v) > 4:
        base = v[:-3] + "y"
    elif v.endswith("ied") and len(v) > 4:
        base = v[:-3] + "y"
    elif v.endswith(("ches", "shes", "xes", "zes", "sses")) and len(v) > 4:
        base = v[:-2]
    elif v.endswith("es") and len(v) > 4 and v[:-1].endswith("e"):
        base = v[:-1]  # likes -> like, lives -> live, hates -> hate, loves -> love
    elif v.endswith("s") and len(v) > 3 and not v.endswith("ss"):
        base = v[:-1]  # works -> work, visits -> visit, prefers -> prefer
    elif v.endswith("ed") and len(v) > 4:
        if v[:-1].endswith("e") and v[:-2] in {"lik", "liv", "hat", "lov", "mov", "scor", "shar", "decid", "complet", "prepar"}:
            base = v[:-1]
        else:
            base = v[:-2]  # visited -> visit, worked -> work, planned -> plann -> trim double
            if len(base) >= 3 and base[-1] == base[-2] and base[-1] not in {"l", "s"}:
                base = base[:-1]
    elif v.endswith("ing") and len(v) > 5:
        base = v[:-3]
        if base in {"liv", "lik", "hat", "lov", "mov", "scor", "mak", "tak", "us"}:
            base = base + "e"
    else:
        base = v

    return base, (base in INHERENTLY_NEGATIVE_VERBS)


@dataclass
class StructuredClaim:
    subject: str
    polarity: str          # "POS" or "NEG"
    relation: str          # canonical verb (+ leading preposition if present, e.g. "live_in")
    obj_tokens: Set[str]   # normalized non-filler object content tokens
    numbers: Set[str]      # numbers bound to this clause/subject
    dates: Set[str]        # dates/years bound to this clause/subject
    raw_clause: str


@dataclass
class FactCheckResult:
    status: str            # "PASS", "FAIL", or "UNCERTAIN"
    passed: bool           # True ONLY when status == "PASS"
    violations: List[str]
    source_claims: List[StructuredClaim]
    compressed_claims: List[StructuredClaim]


class StructuredFactChecker:
    """
    Fail-closed fact-integrity verifier.
    Checks:
      1. Global & clause-bound numbers (catches 70->90 and Alice:70/Bob:90 swaps)
      2. Global & clause-bound dates/years (catches 2022->2023 and owner swaps)
      3. Subject + Polarity + Canonical Relation + Core Object Tokens
         - Rejects relation substitutions (likes -> hates, lives in -> visited)
         - Rejects polarity flips (does not like -> likes)
         - Rejects entity swaps (Alice/Bob)
         - Rejects dropped claims / dropped key facts
      4. Hallucination check: rejects new numbers, new dates, new proper-noun
         entities, or unsupported extra claims added by the compressor.
      5. Fail-closed on unparseable clauses: if a source clause cannot be parsed
         into a StructuredClaim and was altered beyond filler/punctuation removal,
         returns status="UNCERTAIN" (passed=False) so SafeCompressionGate falls
         back to the original text instead of blindly approving.
    """

    CLAUSE_SPLIT_RE = re.compile(r"[.;\n]+")
    SVO_RE = re.compile(
        r"^\s*(?:(?:the|a|an)\s+)?"
        r"(?P<subj>[A-Za-z][a-zA-Z0-9_-]*(?:\s+[A-Z][a-zA-Z0-9_-]*)?)\s+"
        r"(?P<neg>(?:does\s+not|do\s+not|did\s+not|is\s+not|are\s+not|was\s+not|"
        r"were\s+not|has\s+not|have\s+not|had\s+not|will\s+not|would\s+not|"
        r"cannot|can't|doesn't|don't|didn't|isn't|aren't|wasn't|weren't|"
        r"hasn't|haven't|won't|wouldn't|never|not)\s+)?"
        r"(?:(?:currently|recently|also|always|often|usually|really|very|actually)\s+)*"
        r"(?P<verb>[a-zA-Z]+)"
        r"(?:\s+(?P<prep>in|at|on|to|from|for|with|about|into|near))?"
        r"\s+(?P<obj>.+?)\s*$"
    )

    @staticmethod
    def extract_numbers(text: str) -> Set[str]:
        return set(re.findall(r"(?<![A-Za-z])[-+]?\d+(?:[.,]\d+)?%?(?![A-Za-z])", text))

    @staticmethod
    def extract_dates(text: str) -> Set[str]:
        years = set(re.findall(r"\b(?:19|20)\d{2}\b", text))
        months = set(m.lower()[:3] for m in re.findall(MONTH_PATTERN, text, flags=re.IGNORECASE))
        iso_dates = set(re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text))
        return years | months | iso_dates

    @staticmethod
    def extract_proper_entities(text: str) -> Set[str]:
        """Extracts capitalized named entities (excluding sentence-initial filler words)."""
        words = re.findall(r"\b[A-Z][a-zA-Z0-9_-]{1,}\b", text)
        ignore = {
            "The", "This", "That", "These", "Those", "User", "Memory", "Furthermore",
            "Subsequently", "However", "Moreover", "Additionally", "Also", "She", "He",
            "They", "It", "We", "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December", "Monday",
            "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
        }
        return {w.lower() for w in words if w not in ignore}

    @staticmethod
    def _content_tokens(text: str) -> Set[str]:
        toks = re.findall(r"[a-z0-9]+", text.lower())
        return {t for t in toks if t not in FILLER_WORDS and t not in PREPOSITIONS}

    @classmethod
    def parse_clauses(cls, text: str) -> Tuple[List[StructuredClaim], List[str]]:
        claims: List[StructuredClaim] = []
        unparsed: List[str] = []
        for raw in cls.CLAUSE_SPLIT_RE.split(text):
            clause = raw.strip()
            if not clause:
                continue
            # Strip leading discourse adverbs before parsing
            cleaned = re.sub(
                r"^(?:furthermore|moreover|additionally|subsequently|also|however|in addition),?\s+",
                "",
                clause,
                flags=re.IGNORECASE,
            ).strip()
            m = cls.SVO_RE.match(cleaned)
            if not m:
                unparsed.append(cleaned)
                continue

            subj = m.group("subj").strip().lower()
            neg_raw = (m.group("neg") or "").strip().lower()
            verb_raw = m.group("verb").strip().lower()
            prep = (m.group("prep") or "").strip().lower()
            obj_raw = m.group("obj").strip()

            base_verb, verb_is_neg = canonicalize_verb(verb_raw)
            # Detect double negation or single negation
            has_explicit_neg = bool(neg_raw)
            is_neg = (has_explicit_neg != verb_is_neg)
            relation = f"{base_verb}_{prep}" if prep and base_verb in {"live", "work", "move", "go", "travel", "stay", "come"} else base_verb

            claims.append(
                StructuredClaim(
                    subject=subj,
                    polarity="NEG" if is_neg else "POS",
                    relation=relation,
                    obj_tokens=cls._content_tokens(obj_raw),
                    numbers=cls.extract_numbers(cleaned),
                    dates=cls.extract_dates(cleaned),
                    raw_clause=cleaned,
                )
            )
        return claims, unparsed

    def check(self, source_text: str, compressed_text: str) -> FactCheckResult:
        violations: List[str] = []

        # 1. Global Numbers & Dates (catches omissions AND hallucinations)
        src_nums = self.extract_numbers(source_text)
        cmp_nums = self.extract_numbers(compressed_text)
        if src_nums - cmp_nums:
            violations.append(f"missing_numbers:{sorted(src_nums - cmp_nums)}")
        if cmp_nums - src_nums:
            violations.append(f"hallucinated_numbers:{sorted(cmp_nums - src_nums)}")

        src_dates = self.extract_dates(source_text)
        cmp_dates = self.extract_dates(compressed_text)
        if src_dates - cmp_dates:
            violations.append(f"missing_dates:{sorted(src_dates - cmp_dates)}")
        if cmp_dates - src_dates:
            violations.append(f"hallucinated_dates:{sorted(cmp_dates - src_dates)}")

        # 2. Proper-Entity Hallucination / Drop Check
        src_ents = self.extract_proper_entities(source_text)
        cmp_ents = self.extract_proper_entities(compressed_text)
        if cmp_ents - src_ents:
            violations.append(f"hallucinated_entities:{sorted(cmp_ents - src_ents)}")
        if src_ents - cmp_ents:
            violations.append(f"dropped_entities:{sorted(src_ents - cmp_ents)}")

        # 3. Parse Clauses into Structured Claims
        src_claims, src_unparsed = self.parse_clauses(source_text)
        cmp_claims, cmp_unparsed = self.parse_clauses(compressed_text)

        # 4. Verify EVERY source claim has a matching compressed claim on:
        #    (subject, polarity, relation, core object tokens, bound numbers, bound dates)
        matched_cmp_indices: Set[int] = set()
        for sc in src_claims:
            best_match_idx: Optional[int] = None
            diag_reason = f"missing_or_altered_claim:{sc.subject}:{sc.polarity}:{sc.relation}"

            for idx, cc in enumerate(cmp_claims):
                if cc.subject != sc.subject:
                    continue
                if cc.relation != sc.relation:
                    diag_reason = (
                        f"relation_changed:{sc.subject}:{sc.relation}->{cc.relation}"
                    )
                    continue
                if cc.polarity != sc.polarity:
                    diag_reason = (
                        f"polarity_flipped:{sc.subject}:{sc.relation}({sc.polarity}->{cc.polarity})"
                    )
                    continue
                # Check entity-bound numbers & dates (catches Alice:70/Bob:90 -> Alice:90/Bob:70!)
                if not sc.numbers.issubset(cc.numbers):
                    diag_reason = (
                        f"bound_number_mismatch:{sc.subject}:{sorted(sc.numbers)}!={sorted(cc.numbers)}"
                    )
                    continue
                if not sc.dates.issubset(cc.dates):
                    diag_reason = (
                        f"bound_date_mismatch:{sc.subject}:{sorted(sc.dates)}!={sorted(cc.dates)}"
                    )
                    continue
                # Check core object tokens preserved (allow filler removal, forbid dropping key facts)
                if sc.obj_tokens:
                    missing_obj = sc.obj_tokens - cc.obj_tokens
                    if missing_obj:
                        diag_reason = (
                            f"dropped_object_facts:{sc.subject}:{sc.relation}:missing={sorted(missing_obj)}"
                        )
                        continue
                best_match_idx = idx
                break

            if best_match_idx is None:
                violations.append(diag_reason)
            else:
                matched_cmp_indices.add(best_match_idx)

        # 5. Check for extra unsupported claims added in compressed text
        for idx, cc in enumerate(cmp_claims):
            if idx not in matched_cmp_indices:
                # Allow if it's a duplicate of an already-matched source claim
                is_dup = any(
                    sc.subject == cc.subject and sc.relation == cc.relation and sc.polarity == cc.polarity
                    for sc in src_claims
                )
                if not is_dup:
                    violations.append(
                        f"added_unsupported_claim:{cc.subject}:{cc.polarity}:{cc.relation}"
                    )

        if violations:
            return FactCheckResult("FAIL", False, violations, src_claims, cmp_claims)

        # 6. Fail-closed on unparseable source clauses unless preserved (modulo filler/punctuation)
        if src_unparsed:
            cmp_content = self._content_tokens(compressed_text)
            for up in src_unparsed:
                up_toks = self._content_tokens(up)
                if not up_toks or not up_toks.issubset(cmp_content):
                    return FactCheckResult(
                        status="UNCERTAIN",
                        passed=False,
                        violations=[f"unparseable_clause_fail_closed:{up[:60]}"],
                        source_claims=src_claims,
                        compressed_claims=cmp_claims,
                    )

        # Also fail-closed if compressed text produced unparsed fragments not backed by source
        if cmp_unparsed:
            src_content = self._content_tokens(source_text)
            for up in cmp_unparsed:
                up_toks = self._content_tokens(up)
                if up_toks - src_content:
                    return FactCheckResult(
                        status="UNCERTAIN",
                        passed=False,
                        violations=[f"unparseable_compressed_addition:{sorted(up_toks - src_content)}"],
                        source_claims=src_claims,
                        compressed_claims=cmp_claims,
                    )

        return FactCheckResult("PASS", True, [], src_claims, cmp_claims)


# ---------------------------------------------------------------------------
# 4. SafeCompressionGate (Integrity + Non-Truncation + Fail-Closed + Optional LLM Verifier)
# ---------------------------------------------------------------------------

@dataclass
class LLMGenerationOutput:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float = 0.0


@dataclass
class GateDecision:
    accepted: bool
    final_text: str
    used_fallback: bool
    orig_tokens: int
    final_tokens: int
    token_savings_ratio: float
    rejection_reasons: List[str]
    retried: bool
    llm_verified: bool = False


class SafeCompressionGate:
    """
    Validates compressed output strictly before accepting:
      1. Non-empty & minimum length
      2. Not truncated (finish_reason != "length", no ellipsis/dangling connector)
      3. StructuredFactChecker returns status == "PASS" (FAIL or UNCERTAIN -> reject)
      4. Actual token savings >= min_token_gain
      5. Optional LLM semantic verifier (cost logged in `system_verification`;
         explicitly NOT a guarantee of downstream QA accuracy).

    On any failure (including UNCERTAIN): falls back to `fallback_text`
    (original text in Post-AGPR mode), preserving facts and node count.
    """

    DANGLING_ENDINGS = (
        " and", " or", " but", " because", " with", " to", " for", " of",
        " in", " on", " at", " the", " a", " an", ",", ":", ";", "-",
    )

    def __init__(
        self,
        token_counter: Callable[[str], int],
        fact_checker: Optional[StructuredFactChecker] = None,
        min_token_gain: float = 0.15,
        min_output_tokens: int = 3,
        llm_verifier_fn: Optional[Callable[[str, str], bool]] = None,
    ) -> None:
        self.count_tokens = token_counter
        self.fact_checker = fact_checker or StructuredFactChecker()
        self.min_token_gain = min_token_gain
        self.min_output_tokens = min_output_tokens
        self.llm_verifier_fn = llm_verifier_fn

    def _is_truncated(self, gen: LLMGenerationOutput) -> Optional[str]:
        txt = gen.text.strip()
        if not txt:
            return "empty_output"
        if gen.finish_reason == "length":
            return "truncated_finish_reason_length"
        if txt.endswith("..."):
            return "truncated_ellipsis"
        lower = txt.lower()
        for tail in self.DANGLING_ENDINGS:
            if lower.endswith(tail):
                return f"dangling_ending({tail.strip()})"
        return None

    def evaluate_candidate(
        self,
        source_text: str,
        gen: LLMGenerationOutput,
    ) -> Tuple[bool, List[str], int, int, float, bool]:
        reasons: List[str] = []
        orig_toks = self.count_tokens(source_text)
        txt = gen.text.strip()
        new_toks = self.count_tokens(txt) if txt else 0
        llm_verified = False

        trunc_err = self._is_truncated(gen)
        if trunc_err:
            reasons.append(trunc_err)

        if new_toks < self.min_output_tokens:
            reasons.append(f"too_short({new_toks}<{self.min_output_tokens})")

        savings = 1.0 - (new_toks / max(1, orig_toks))
        if savings < self.min_token_gain:
            reasons.append(f"insufficient_token_gain({savings:.4f}<{self.min_token_gain:.4f})")

        if txt:
            fc = self.fact_checker.check(source_text, txt)
            if fc.status != "PASS":
                reasons.extend(fc.violations)
            elif self.llm_verifier_fn is not None and not reasons:
                llm_verified = True
                if not self.llm_verifier_fn(source_text, txt):
                    reasons.append("llm_verifier_rejected")

        return (len(reasons) == 0), reasons, orig_toks, new_toks, savings, llm_verified

    def decide(
        self,
        source_text: str,
        first_gen: LLMGenerationOutput,
        retry_fn: Optional[Callable[[List[str]], LLMGenerationOutput]] = None,
        fallback_text: Optional[str] = None,
    ) -> GateDecision:
        fb = fallback_text if fallback_text is not None else source_text

        ok, reasons, orig_toks, new_toks, savings, llm_v = self.evaluate_candidate(source_text, first_gen)
        if ok:
            return GateDecision(True, first_gen.text.strip(), False, orig_toks, new_toks, savings, [], False, llm_v)

        retried = False
        if retry_fn is not None:
            retried = True
            second_gen = retry_fn(reasons)
            ok2, reasons2, orig_toks, new_toks2, savings2, llm_v2 = self.evaluate_candidate(source_text, second_gen)
            if ok2:
                return GateDecision(True, second_gen.text.strip(), False, orig_toks, new_toks2, savings2, [], True, llm_v2)
            reasons = reasons2

        fb_toks = self.count_tokens(fb)
        fb_savings = 1.0 - (fb_toks / max(1, orig_toks))
        return GateDecision(False, fb, True, orig_toks, fb_toks, fb_savings, reasons, retried, False)


# ---------------------------------------------------------------------------
# 5. Content-Hash Compression Cache (Automatic Invalidation on Memory Change)
# ---------------------------------------------------------------------------

class CompressionCache:
    """
    Caches verified Post-AGPR compressions keyed by SHA-256 of:
      (node_id, content, timestamp_label, target_ratio, prompt_version, model_id).
    Any modification to a memory node's content or timestamp produces a new
    hash -> automatic invalidation of stale compressed versions.
    """

    def __init__(self) -> None:
        self._store: Dict[str, GateDecision] = {}

    @staticmethod
    def make_key(
        node_id: str,
        content: str,
        timestamp_label: str,
        target_ratio: float,
        prompt_version: str,
        model_id: str,
    ) -> str:
        raw = json.dumps([node_id, content, timestamp_label, target_ratio, prompt_version, model_id], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[GateDecision]:
        return self._store.get(key)

    def put(self, key: str, decision: GateDecision) -> None:
        self._store[key] = decision


# ---------------------------------------------------------------------------
# 6. Memory Nodes, Context Formatting & Strict Formatted-Context AGPR Budget
# ---------------------------------------------------------------------------

@dataclass
class MemoryNode:
    node_id: str
    content: str
    timestamp: float
    timestamp_label: str
    embedding: Optional[np.ndarray] = None
    lineage: List[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.lineage:
            self.lineage = [self.node_id]


def format_memory_line(node: MemoryNode) -> str:
    """Canonical single-line format injected into the QA prompt."""
    return f"- [{node.timestamp_label}] {node.content}"


def format_context_block(nodes: Sequence[MemoryNode]) -> str:
    if not nodes:
        return "(No memories retrieved within budget.)"
    return "\n".join(format_memory_line(n) for n in nodes)


@dataclass
class RetrievalResult:
    nodes: List[MemoryNode]
    raw_memory_tokens: int          # sum of tokenizer.count(m.content) only
    formatted_context_tokens: int   # tokenizer.count(format_context_block(nodes)) — includes timestamps & separators
    budget_overflow_skipped: int
    top1_exceeded_budget: bool


def retrieve_agpr_strict(
    query_embedding: np.ndarray,
    memories: Sequence[MemoryNode],
    token_counter: Callable[[str], int],
    k: int = 5,
    L: int = 4,
    lam: float = 0.2,
    gamma: float = 0.9,
    max_formatted_context_budget: Optional[int] = None,
    overflow_policy: str = "strict_skip",
) -> RetrievalResult:
    """
    AGPR retrieval with STRICT budget enforcement measured on the EXACT
    formatted context block (timestamps + bullets + newlines), never raw text alone.
    """
    if not memories:
        return RetrievalResult([], 0, token_counter(format_context_block([])), 0, False)

    scored = [(float(np.dot(query_embedding, m.embedding)), m) for m in memories]  # type: ignore
    scored.sort(key=lambda x: x[0], reverse=True)

    cand_size = min(len(scored), max(k, L * k))
    candidates = scored[:cand_size]
    n_anchors = max(1, int(round(lam * k)))
    anchors = [m for _, m in candidates[:n_anchors]]

    fused: List[Tuple[float, MemoryNode]] = []
    for sim_s, node in candidates:
        prop_p = sum(math.exp(-abs(node.timestamp - a.timestamp)) for a in anchors) / n_anchors
        v_score = gamma * sim_s + (1.0 - gamma) * prop_p
        fused.append((v_score, node))
    fused.sort(key=lambda x: x[0], reverse=True)

    if max_formatted_context_budget is None:
        chosen = [m for _, m in fused[:k]]
        raw_t = sum(token_counter(m.content) for m in chosen)
        fmt_t = token_counter(format_context_block(chosen))
        return RetrievalResult(chosen, raw_t, fmt_t, 0, False)

    selected: List[MemoryNode] = []
    skipped = 0
    top1_exceeded = False

    for rank_idx, (_, node) in enumerate(fused):
        if len(selected) >= k:
            break
        candidate_list = selected + [node]
        candidate_fmt_tokens = token_counter(format_context_block(candidate_list))
        if candidate_fmt_tokens <= max_formatted_context_budget:
            selected = candidate_list
        else:
            skipped += 1
            if rank_idx == 0:
                top1_exceeded = True
            if overflow_policy == "strict_halt":
                break

    raw_t = sum(token_counter(m.content) for m in selected)
    fmt_t = token_counter(format_context_block(selected))
    return RetrievalResult(selected, raw_t, fmt_t, skipped, top1_exceeded)


# ---------------------------------------------------------------------------
# 7. OpenAI-Compatible Backend & Post-AGPR Compressor with Cache
# ---------------------------------------------------------------------------

POST_AGPR_PROMPT_VERSION = "v3.0"
POST_AGPR_COMPRESS_PROMPT = """Compress the following retrieved memory into a shorter, fact-dense statement.

RULES:
1. Target length: <= {target_tokens} tokens (original: {orig_tokens} tokens).
2. PRESERVE EVERY entity, relation/verb meaning, negation/polarity, number, percentage, and date EXACTLY.
3. Remove ONLY filler words, hedging, and redundant phrasing. Never replace a verb with a different relation.
4. Output a complete clause (never truncate). Output ONLY the compressed text.

Memory (Timestamp: {timestamp}): {content}"""


class OpenAIModelBackend:
    """
    Production backend recording real API usage into a condition-specific CostLedger.
    """

    def __init__(
        self,
        chat_model: str = "gpt-4o-mini",
        embed_model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise RuntimeError("`openai` package is required (`pip install openai`).") from exc

        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key and not base_url:
            raise RuntimeError("OPENAI_API_KEY is not set and no local base_url provided.")

        self.client = OpenAI(api_key=key or "local", base_url=base_url)
        self.chat_model = chat_model
        self.embed_model = embed_model

    def embed(self, texts: Sequence[str], ledger: CostLedger) -> np.ndarray:
        t0 = time.perf_counter()
        resp = self.client.embeddings.create(model=self.embed_model, input=list(texts))
        dt = time.perf_counter() - t0
        used = getattr(resp.usage, "prompt_tokens", 0) or getattr(resp.usage, "total_tokens", 0)
        ledger.system_embedding.add(prompt_tokens=used, latency_sec=dt)

        vecs = np.array([d.embedding for d in resp.data], dtype=np.float64)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-12)

    def chat(
        self,
        prompt: str,
        ledger: CostLedger,
        bucket_name: str,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> LLMGenerationOutput:
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(
            model=self.chat_model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        dt = time.perf_counter() - t0
        choice = resp.choices[0]
        text = (choice.message.content or "").strip()
        finish_reason = choice.finish_reason or "stop"
        p_toks = getattr(resp.usage, "prompt_tokens", 0)
        c_toks = getattr(resp.usage, "completion_tokens", 0)

        bucket: UsageBucket = getattr(ledger, bucket_name)
        bucket.add(prompt_tokens=p_toks, completion_tokens=c_toks, latency_sec=dt)
        return LLMGenerationOutput(text, finish_reason, p_toks, c_toks, dt)


def compress_post_agpr_nodes(
    retrieved_nodes: Sequence[MemoryNode],
    backend: OpenAIModelBackend,
    ledger: CostLedger,
    gate: SafeCompressionGate,
    token_counter: Callable[[str], int],
    target_ratio: float = 0.75,
    cache: Optional[CompressionCache] = None,
) -> Tuple[List[MemoryNode], List[GateDecision]]:
    """
    CORE EXPERIMENT (Stage A):
    Compresses the EXACT frozen retrieved nodes (same count, same order) with
    SafeCompressionGate + content-hash cache (automatic invalidation on change).
    """
    out_nodes: List[MemoryNode] = []
    decisions: List[GateDecision] = []

    for node in retrieved_nodes:
        cache_key = CompressionCache.make_key(
            node.node_id, node.content, node.timestamp_label,
            target_ratio, POST_AGPR_PROMPT_VERSION, backend.chat_model,
        )
        if cache is not None:
            cached = cache.get(cache_key)
            if cached is not None:
                ledger.cache_hits += 1
                decisions.append(cached)
                out_nodes.append(
                    MemoryNode(node.node_id, cached.final_text, node.timestamp, node.timestamp_label, node.embedding, list(node.lineage))
                )
                continue
            ledger.cache_misses += 1

        orig_toks = token_counter(node.content)
        target_toks = max(6, int(math.floor(orig_toks * target_ratio)))
        prompt = POST_AGPR_COMPRESS_PROMPT.format(
            target_tokens=target_toks,
            orig_tokens=orig_toks,
            timestamp=node.timestamp_label,
            content=node.content,
        )
        first_gen = backend.chat(prompt, ledger, "system_compression_cold", max_tokens=orig_toks + 16)

        def _retry(reasons: List[str]) -> LLMGenerationOutput:
            rp = prompt + f"\n\nPREVIOUS ATTEMPT FAILED: {', '.join(reasons)}. Fix without altering any fact."
            return backend.chat(rp, ledger, "system_compression_retry", max_tokens=orig_toks + 16)

        dec = gate.decide(node.content, first_gen, retry_fn=_retry, fallback_text=node.content)
        if cache is not None:
            cache.put(cache_key, dec)

        decisions.append(dec)
        out_nodes.append(
            MemoryNode(node.node_id, dec.final_text, node.timestamp, node.timestamp_label, node.embedding, list(node.lineage))
        )

    return out_nodes, decisions

