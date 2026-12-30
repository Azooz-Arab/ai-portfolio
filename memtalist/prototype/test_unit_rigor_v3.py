"""
Comprehensive Unit & Invariant Test Suite for v3 (Offline Logic Verification ONLY)
==================================================================================
NOTE: Passing these unit tests verifies code invariants, error catching,
statistical logic, cache invalidation, and cost accounting ONLY.
It does NOT prove real-world LLM token savings or QA Accuracy preservation.
"""

from __future__ import annotations

import os
import tempfile

import numpy as np

from eval_protocol_v3 import (
    ExperimentManifest,
    QAItem,
    QAPredictionRecord,
    load_locked_dev_decision,
    paired_cluster_bootstrap_ci,
    render_non_inferiority_verdict,
    save_locked_dev_decision,
    split_conversations_dev_test,
)
from token_aware_memforest_v3 import (
    CompressionCache,
    CostLedger,
    LLMGenerationOutput,
    MemoryNode,
    RealTokenizer,
    SafeCompressionGate,
    StructuredFactChecker,
    format_context_block,
    retrieve_agpr_strict,
)


def _unit_tok(text: str) -> int:
    """Strictly for unit tests; benchmarks require RealTokenizer(tiktoken)."""
    return len(text.split())


def test_structured_fact_checker_adversarial_and_valid() -> None:
    fc = StructuredFactChecker()

    # --- A. Adversarial Error Cases (ALL MUST FAIL / UNCERTAIN) ---
    adversarial_cases = [
        ("Relation swap: likes -> hates", "Alice likes tea.", "Alice hates tea."),
        ("Polarity flip: does not like -> likes", "Alice does not like tea.", "Alice likes tea."),
        ("Relation change: lives in -> visited", "Maha lives in Jeddah.", "Maha visited Jeddah."),
        ("Entity swap: Alice/Bob", "Alice likes tea. Bob dislikes tea.", "Bob likes tea. Alice dislikes tea."),
        ("Numeric owner swap (same global numbers!)", "Alice scored 70. Bob scored 90.", "Alice scored 90. Bob scored 70."),
        ("Date owner swap (same global years!)", "Alice graduated in 2022. Bob graduated in 2024.", "Alice graduated in 2024. Bob graduated in 2022."),
        ("Dropped independent fact", "Alice likes green tea. Bob lives in Riyadh.", "Alice likes green tea."),
        ("Hallucinated entity added", "Alice likes tea.", "Alice likes tea with Omar."),
        ("Hallucinated number added", "Alice likes tea.", "Alice likes 3 cups of tea."),
        ("Unparseable complex sentence altered (fail-closed -> UNCERTAIN)",
         "despite heavy rain and traffic delays, attending the workshop remained worthwhile.",
         "despite heavy rain, the workshop was cancelled."),
    ]

    for label, src, cmp_txt in adversarial_cases:
        res = fc.check(src, cmp_txt)
        assert not res.passed, f"FAILED TO CATCH [{label}]: got status={res.status}"
        print(f"  [CAUGHT/{res.status:<9}] {label} -> {res.violations[0]}")

    # --- B. Valid Lossless Compressions (ALL MUST PASS so savings != 0%) ---
    valid_cases = [
        (
            "Filler & adverb removal",
            "Alice actually really likes the green tea.",
            "Alice likes green tea.",
        ),
        (
            "Discourse connector & redundant phrasing removal",
            "Furthermore, Maha currently lives in Jeddah. Additionally, Omar works in Riyadh.",
            "Maha lives in Jeddah; Omar works in Riyadh.",
        ),
        (
            "Exact fact deduplication",
            "Alice likes green tea. Alice really likes the green tea.",
            "Alice likes green tea.",
        ),
        (
            "Preserving numbers, dates & negation while trimming filler",
            "Furthermore, Alice does not like coffee. Bob scored 90 in June 2024.",
            "Alice does not like coffee; Bob scored 90, June 2024.",
        ),
    ]

    for label, src, cmp_txt in valid_cases:
        res = fc.check(src, cmp_txt)
        assert res.passed and res.status == "PASS", (
            f"FALSE REJECTION on valid compression [{label}]: status={res.status}, violations={res.violations}"
        )
        savings = (1.0 - _unit_tok(cmp_txt) / _unit_tok(src)) * 100.0
        print(f"  [VALID/PASS     ] {label} (unit token reduction: {savings:.1f}%)")


def test_fail_closed_gate_and_cache_invalidation() -> None:
    gate = SafeCompressionGate(token_counter=_unit_tok, min_token_gain=0.15)
    src = "Despite heavy rain and traffic delays, attending the workshop remained worthwhile."
    # Unparseable altered text -> UNCERTAIN -> gate MUST fall back to original
    dec = gate.decide(src, LLMGenerationOutput("Workshop cancelled.", "stop", 20, 2))
    assert not dec.accepted and dec.used_fallback and dec.final_text == src
    print("  [PASS] Gate falls back to original on UNCERTAIN parse")

    # Cache invalidation test when memory content changes
    cache = CompressionCache()
    k1 = CompressionCache.make_key("M1", "Maha lives in Jeddah.", "2024", 0.75, "v3.0", "gpt-4o-mini")
    k2 = CompressionCache.make_key("M1", "Maha moved to Riyadh.", "2025", 0.75, "v3.0", "gpt-4o-mini")
    assert k1 != k2, "Cache key failed to invalidate on content change!"
    cache.put(k1, dec)
    assert cache.get(k1) is not None and cache.get(k2) is None
    print("  [PASS] CompressionCache invalidates automatically on memory content/timestamp update")


def test_non_inferiority_verdict_and_cluster_bootstrap() -> None:
    def _make_recs(scores_by_conv):
        recs = []
        idx = 0
        for cid, sc_list in scores_by_conv.items():
            for s, tok in sc_list:
                idx += 1
                recs.append(QAPredictionRecord(
                    qid=f"Q{idx}", conversation_id=cid, question="q", gold_answer="g",
                    pred_answer="p", correct=s, error_type="none" if s else "other",
                    f1=float(s), b1=float(s), raw_memory_tokens=tok,
                    formatted_context_tokens=tok, full_prompt_tokens=tok + 20,
                    api_prompt_tokens=tok + 20, api_completion_tokens=10,
                    fallback_count=0, total_nodes_in_context=2, top1_budget_overflow=False,
                ))
        return recs

    # Case 1: Delta = 0.0 pp, huge CI [-20, +20], 30% savings -> MUST BE INCONCLUSIVE (NOT PASS!)
    base_inc = _make_recs({"C1": [(1, 100), (1, 100)], "C2": [(0, 100), (0, 100)], "C3": [(1, 100), (0, 100)]})
    treat_inc = _make_recs({"C1": [(0, 70), (1, 70)], "C2": [(1, 70), (0, 70)], "C3": [(1, 70), (0, 70)]})
    st_inc = paired_cluster_bootstrap_ci(base_inc, treat_inc, n_resamples=2000, seed=42)
    code_inc, msg_inc = render_non_inferiority_verdict(st_inc, margin_pp=1.5, min_token_savings_pct=15.0)
    assert code_inc == "INCONCLUSIVE", f"Expected INCONCLUSIVE, got {code_inc}: {msg_inc}"
    print(f"  [PASS] Wide CI around 0 -> {code_inc}: {msg_inc}")

    # Case 2: Proven degradation worse than -1.5 pp -> FAIL_DEGRADATION_PROVEN
    base_deg = _make_recs({f"C{i}": [(1, 100), (1, 100)] for i in range(10)})
    treat_deg = _make_recs({f"C{i}": [(0, 60), (0, 60)] for i in range(10)})
    st_deg = paired_cluster_bootstrap_ci(base_deg, treat_deg, n_resamples=2000, seed=42)
    code_deg, msg_deg = render_non_inferiority_verdict(st_deg, margin_pp=1.5, min_token_savings_pct=15.0)
    assert code_deg == "FAIL_DEGRADATION_PROVEN", f"Expected FAIL_DEGRADATION_PROVEN, got {code_deg}"
    print(f"  [PASS] Clear accuracy drop -> {code_deg}")

    # Case 3: Exact match across all clusters + 30% token savings -> PASS_NON_INFERIOR
    base_ok = _make_recs({f"C{i}": [(1, 100), (1, 100)] for i in range(10)})
    treat_ok = _make_recs({f"C{i}": [(1, 70), (1, 70)] for i in range(10)})
    st_ok = paired_cluster_bootstrap_ci(base_ok, treat_ok, n_resamples=2000, seed=42)
    code_ok, _ = render_non_inferiority_verdict(st_ok, margin_pp=1.5, min_token_savings_pct=15.0)
    assert code_ok == "PASS_NON_INFERIOR" and st_ok.bootstrap_unit == "conversation_cluster"
    print(f"  [PASS] Tight CI >= -1.5 pp + 30% savings -> {code_ok} (unit={st_ok.bootstrap_unit})")

    # Case 4: qid mismatch MUST raise ValueError
    try:
        paired_cluster_bootstrap_ci(base_ok[:-1], treat_ok)
        raise AssertionError("Should have raised ValueError on qid mismatch!")
    except ValueError:
        print("  [PASS] qid mismatch cleanly rejected")


def test_dev_test_split_lock_and_manifest_guard() -> None:
    # Placeholder commit hash MUST be rejected for OFFICIAL_MEMFOREST_BASELINE
    try:
        ExperimentManifest(
            official_memforest_repo="https://github.com/Celina-love-sweet/MemForest",
            official_commit_hash="<PIN_AFTER_GIT_CLONE>",
            baseline_label="OFFICIAL_MEMFOREST_BASELINE",
            dataset_name="LoCoMo",
        )
        raise AssertionError("Manifest accepted placeholder commit hash!")
    except ValueError:
        print("  [PASS] Manifest rejected <PIN_AFTER_GIT_CLONE> placeholder")

    # Conversation-level Dev/Test split + lockfile leakage guard
    items = [QAItem(f"Q{i}", f"Conv{i % 5}", "q", "a") for i in range(20)]
    dev_i, test_i, dev_c, test_c = split_conversations_dev_test(items, dev_fraction=0.4, seed=42)
    assert set(dev_c).isdisjoint(set(test_c)) and len(dev_i) + len(test_i) == 20

    valid_manifest = ExperimentManifest(
        official_memforest_repo="https://github.com/Celina-love-sweet/MemForest",
        official_commit_hash="a" * 40,
        baseline_label="OFFICIAL_MEMFOREST_BASELINE",
        dataset_name="LoCoMo",
    )
    with tempfile.TemporaryDirectory() as td:
        lp = os.path.join(td, "locked_dev.json")
        save_locked_dev_decision(lp, valid_manifest, dev_c, test_c, 0.75, {})
        loaded = load_locked_dev_decision(lp, test_i)
        assert loaded["locked_target_ratio"] == 0.75
        try:
            load_locked_dev_decision(lp, dev_i)  # passing Dev items as Test MUST fail!
            raise AssertionError("Leakage guard failed!")
        except RuntimeError:
            print("  [PASS] Conversation-level Dev/Test split & leakage guard verified")


def test_strict_formatted_budget_and_per_condition_ledger() -> None:
    # Formatted context includes "- [2024-05-01] " overhead (2 extra unit tokens)
    e1 = np.array([1.0, 0.0])
    m1 = MemoryNode("M1", "Alice likes tea", 1.0, "2024-05-01", embedding=e1)
    # Raw content = 3 tokens, formatted line "- [2024-05-01] Alice likes tea" = 5 tokens!
    res = retrieve_agpr_strict(e1, [m1], _unit_tok, k=1, max_formatted_context_budget=4)
    assert len(res.nodes) == 0 and res.top1_exceeded_budget, (
        "FAILED: budget checked raw content (3<=4) instead of formatted context (5>4)!"
    )
    print("  [PASS] Strict budget measures formatted context (incl. timestamp/bullet), not raw text alone")

    # Separate CostLedgers per condition (cold vs warm + eval separation)
    l_base = CostLedger("baseline")
    l_comp = CostLedger("post_agpr_0.75")
    l_base.system_qa_generation.add(1000, 50, 0.4)
    l_comp.system_compression_cold.add(800, 150, 0.5)
    l_comp.system_qa_generation.add(700, 50, 0.3)
    l_comp.eval_llm_judge.add(500, 30, 0.2)
    sb, sc = l_base.summary(shared_amortized_usd=0.001), l_comp.summary(shared_amortized_usd=0.001)
    assert sb["condition"] == "baseline" and sc["condition"] == "post_agpr_0.75"
    assert sc["system_cold_start_usd"] > sc["system_warm_cache_usd"]
    assert sc["eval_only_judge_usd"] > 0
    print("  [PASS] Separate per-condition CostLedgers (Cold vs Warm vs Eval vs Shared) verified")

    # RealTokenizer refuses unknown model / missing tiktoken
    try:
        RealTokenizer("unknown-custom-model-xyz")
        raise AssertionError("RealTokenizer should fail without tiktoken or on unknown model!")
    except (RuntimeError, ValueError):
        print("  [PASS] RealTokenizer refuses missing tiktoken / unknown model fallback")


if __name__ == "__main__":
    print("1. Testing StructuredFactChecker (Adversarial Errors & Valid Compressions):")
    test_structured_fact_checker_adversarial_and_valid()
    print("\n2. Testing Fail-Closed Gate & Content-Hash Cache Invalidation:")
    test_fail_closed_gate_and_cache_invalidation()
    print("\n3. Testing Cluster-Aware Paired Bootstrap & Non-Inferiority Verdict:")
    test_non_inferiority_verdict_and_cluster_bootstrap()
    print("\n4. Testing Conversation-Level Dev/Test Split & Commit Pinning:")
    test_dev_test_split_lock_and_manifest_guard()
    print("\n5. Testing Strict Formatted-Context Budget & Per-Condition CostLedger:")
    test_strict_formatted_budget_and_per_condition_ledger()
    print("\nALL V3 UNIT & INVARIANT TESTS PASSED.")

