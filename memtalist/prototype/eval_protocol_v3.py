"""
Scientific Evaluation Protocol v3 for Token-Aware MemForest
===========================================================
Implements:
  1. Official MemForest Git Commit Verification (`resolve_official_commit_hash`):
     refuses placeholder `<PIN_AFTER_GIT_CLONE>` and refuses to label any
     unpinned or approximate run as "OFFICIAL_MEMFOREST_BASELINE".
  2. True Conversation-Level Dev/Test Split (`split_conversations_dev_test`)
     with locked JSON config persistence (`locked_dev_config.json`) BEFORE
     running held-out Test ONCE.
  3. Cluster-Aware Paired Bootstrap Non-Inferiority Test (`paired_cluster_bootstrap_ci`
     + `render_non_inferiority_verdict`):
       - Matches records strictly by `qid` (raises on mismatch).
       - Resamples whole `conversation_id` clusters to respect within-dialogue
         correlation.
       - Uses UNROUNDED raw floats for all verdict decisions.
       - Distinguishes PASS_NON_INFERIOR, INCONCLUSIVE, FAIL_DEGRADATION_PROVEN,
         and FAIL_INSUFFICIENT_TOKEN_SAVINGS.
  4. Separate `CostLedger` per condition + explicit shared-cost amortization +
     net economic balance (QA prompt savings vs compression cost).
  5. Core Experiment (Single Frozen Retrieval -> Baseline vs Post-AGPR) strictly
     separated from Additional Experiments (Budgeted Retrieval / 2x2).
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from token_aware_memforest_v3 import (
    CompressionCache,
    CostLedger,
    MemoryNode,
    OpenAIModelBackend,
    RealTokenizer,
    SafeCompressionGate,
    compress_post_agpr_nodes,
    format_context_block,
    retrieve_agpr_strict,
)


# ---------------------------------------------------------------------------
# 1. Official Repo Commit Pinning & Manifest
# ---------------------------------------------------------------------------

def resolve_official_commit_hash(repo_dir: str, allow_dirty: bool = False) -> str:
    """
    Verifies a real local clone of https://github.com/Celina-love-sweet/MemForest
    and returns its exact 40-char git commit SHA. Refuses placeholders or dirty trees.
    """
    if not os.path.isdir(repo_dir):
        raise FileNotFoundError(
            f"Official MemForest repo directory not found at '{repo_dir}'. "
            "Clone https://github.com/Celina-love-sweet/MemForest first; "
            "do NOT label an approximate reimplementation as Official Baseline."
        )
    sha = subprocess.check_output(
        ["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True
    ).strip()
    if not re.fullmatch(r"[0-9a-f]{40}", sha):
        raise ValueError(f"Invalid git commit SHA: '{sha}'")

    if not allow_dirty:
        status = subprocess.check_output(
            ["git", "-C", repo_dir, "status", "--porcelain"], text=True
        ).strip()
        if status:
            raise RuntimeError(
                f"Official MemForest repo at '{repo_dir}' has uncommitted changes. "
                "Commit or stash changes so the baseline commit hash is reproducible."
            )
    return sha


@dataclass(frozen=True)
class ExperimentManifest:
    official_memforest_repo: str
    official_commit_hash: str
    baseline_label: str              # "OFFICIAL_MEMFOREST_BASELINE" ONLY if commit SHA verified
    dataset_name: str
    chat_model: str = "gpt-4o-mini"
    embed_model: str = "text-embedding-3-small"
    judge_model: str = "gpt-4o-mini"
    seed: int = 42
    dev_fraction: float = 0.30
    # Pre-registered Non-Inferiority Margin (percentage points)
    non_inferiority_margin_pp: float = 1.5
    min_required_token_savings_pct: float = 15.0
    dev_ratio_sweep: Tuple[float, ...] = (0.85, 0.75, 0.65, 0.55)

    def __post_init__(self) -> None:
        if self.baseline_label == "OFFICIAL_MEMFOREST_BASELINE":
            if not re.fullmatch(r"[0-9a-f]{40}", self.official_commit_hash):
                raise ValueError(
                    "OFFICIAL_MEMFOREST_BASELINE requires a real 40-char git commit SHA, "
                    f"got '{self.official_commit_hash}'."
                )


# ---------------------------------------------------------------------------
# 2. Conversation-Level Dev / Test Split (Zero Dialogue Leakage)
# ---------------------------------------------------------------------------

@dataclass
class QAItem:
    qid: str
    conversation_id: str
    question: str
    gold_answer: str
    category: str = "general"


def split_conversations_dev_test(
    qa_items: Sequence[QAItem],
    dev_fraction: float = 0.30,
    seed: int = 42,
) -> Tuple[List[QAItem], List[QAItem], List[str], List[str]]:
    """
    Splits QA items strictly at the `conversation_id` level so no dialogue
    appears in both Dev and Test. Raises if < 2 conversations exist.
    """
    conv_ids = sorted({item.conversation_id for item in qa_items})
    if len(conv_ids) < 2:
        raise ValueError(
            f"Need at least 2 distinct conversations for a leak-free Dev/Test split; got {len(conv_ids)}."
        )

    rng = np.random.default_rng(seed)
    shuffled = list(conv_ids)
    rng.shuffle(shuffled)

    n_dev = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * dev_fraction))))
    dev_convs = sorted(shuffled[:n_dev])
    test_convs = sorted(shuffled[n_dev:])

    dev_set, test_set = set(dev_convs), set(test_convs)
    assert dev_set.isdisjoint(test_set), "Conversation leakage detected!"

    dev_items = [q for q in qa_items if q.conversation_id in dev_set]
    test_items = [q for q in qa_items if q.conversation_id in test_set]
    return dev_items, test_items, dev_convs, test_convs


# ---------------------------------------------------------------------------
# 3. QA Prediction Records, F1 / BLEU-1, and Real Prompt/API Token Logging
# ---------------------------------------------------------------------------

@dataclass
class QAPredictionRecord:
    qid: str
    conversation_id: str
    question: str
    gold_answer: str
    pred_answer: str
    correct: int                      # 1 or 0
    error_type: str
    f1: float
    b1: float
    raw_memory_tokens: int            # sum(tok(m.content))
    formatted_context_tokens: int     # tok(format_context_block(nodes)) incl. dates/bullets
    full_prompt_tokens: int           # tok(full_qa_prompt)
    api_prompt_tokens: int            # actual response.usage.prompt_tokens
    api_completion_tokens: int        # actual response.usage.completion_tokens
    fallback_count: int
    total_nodes_in_context: int
    top1_budget_overflow: bool


def _normalize_tokens(text: str) -> List[str]:
    text = re.sub(r"[^\w\s]", " ", text.lower())
    return [t for t in text.split() if t not in {"a", "an", "the"}]


def compute_f1_and_b1(pred: str, gold: str) -> Tuple[float, float]:
    p_toks = _normalize_tokens(pred)
    g_toks = _normalize_tokens(gold)
    if not p_toks and not g_toks:
        return 1.0, 1.0
    if not p_toks or not g_toks:
        return 0.0, 0.0

    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0, 0.0

    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    f1 = 2 * prec * rec / (prec + rec)
    bp = 1.0 if len(p_toks) >= len(g_toks) else math.exp(1.0 - len(g_toks) / len(p_toks))
    return f1, bp * prec


# ---------------------------------------------------------------------------
# 4. Cluster-Aware Paired Bootstrap & Non-Inferiority Decision Rule
# ---------------------------------------------------------------------------

@dataclass
class NonInferiorityStats:
    n_questions: int
    n_clusters: int
    bootstrap_unit: str              # "conversation_cluster" or "question"
    baseline_acc_pct_raw: float
    treatment_acc_pct_raw: float
    delta_acc_pp_raw: float          # UNROUNDED treatment - baseline (pp)
    ci_low_pp_raw: float             # UNROUNDED lower bound of 95% CI
    ci_high_pp_raw: float            # UNROUNDED upper bound of 95% CI
    token_savings_pct_raw: float     # UNROUNDED formatted_context_tokens savings (%)


def paired_cluster_bootstrap_ci(
    baseline_recs: Sequence[QAPredictionRecord],
    treatment_recs: Sequence[QAPredictionRecord],
    n_resamples: int = 10_000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> NonInferiorityStats:
    """
    Matches baseline & treatment strictly by `qid` (never positional order),
    then performs conversation-clustered paired bootstrap resampling to account
    for correlation among questions within the same conversation.
    Returns UNROUNDED float statistics for decision logic.
    """
    b_map = {r.qid: r for r in baseline_recs}
    t_map = {r.qid: r for r in treatment_recs}

    if len(b_map) != len(baseline_recs) or len(t_map) != len(treatment_recs):
        raise ValueError("Duplicate qid detected in prediction records.")
    if set(b_map.keys()) != set(t_map.keys()):
        missing_in_t = sorted(set(b_map.keys()) - set(t_map.keys()))[:5]
        missing_in_b = sorted(set(t_map.keys()) - set(b_map.keys()))[:5]
        raise ValueError(
            f"qid mismatch between baseline and treatment! "
            f"missing_in_treatment={missing_in_t}, missing_in_baseline={missing_in_b}"
        )
    if not b_map:
        raise ValueError("Cannot compute statistics on empty record set.")

    qids = sorted(b_map.keys())
    clusters: Dict[str, List[float]] = defaultdict(list)
    b_vals, t_vals = [], []
    base_fmt_toks, treat_fmt_toks = 0, 0

    for qid in qids:
        br, tr = b_map[qid], t_map[qid]
        if br.conversation_id != tr.conversation_id:
            raise ValueError(f"conversation_id mismatch for qid={qid}")
        b_vals.append(float(br.correct))
        t_vals.append(float(tr.correct))
        clusters[br.conversation_id].append((float(tr.correct) - float(br.correct)) * 100.0)
        base_fmt_toks += br.formatted_context_tokens
        treat_fmt_toks += tr.formatted_context_tokens

    base_acc_raw = float(np.mean(b_vals) * 100.0)
    treat_acc_raw = float(np.mean(t_vals) * 100.0)
    delta_raw = treat_acc_raw - base_acc_raw
    tok_savings_raw = (1.0 - (treat_fmt_toks / max(1, base_fmt_toks))) * 100.0

    cluster_keys = sorted(clusters.keys())
    n_clusters = len(cluster_keys)
    rng = np.random.default_rng(seed)

    if n_clusters >= 2 and n_clusters < len(qids):
        # Cluster-level paired bootstrap: resample conversations with replacement
        # Weight each resampled conversation by its question count (exact ratio estimator)
        c_sums = np.array([sum(clusters[k]) for k in cluster_keys], dtype=np.float64)
        c_lens = np.array([len(clusters[k]) for k in cluster_keys], dtype=np.float64)
        idx = rng.integers(0, n_clusters, size=(n_resamples, n_clusters))
        boot_means = c_sums[idx].sum(axis=1) / c_lens[idx].sum(axis=1)
        unit = "conversation_cluster"
    else:
        diffs = (np.array(t_vals) - np.array(b_vals)) * 100.0
        idx = rng.integers(0, len(diffs), size=(n_resamples, len(diffs)))
        boot_means = diffs[idx].mean(axis=1)
        unit = "question"

    alpha = (1.0 - ci_level) / 2.0
    ci_low_raw = float(np.quantile(boot_means, alpha))
    ci_high_raw = float(np.quantile(boot_means, 1.0 - alpha))

    return NonInferiorityStats(
        n_questions=len(qids),
        n_clusters=n_clusters,
        bootstrap_unit=unit,
        baseline_acc_pct_raw=base_acc_raw,
        treatment_acc_pct_raw=treat_acc_raw,
        delta_acc_pp_raw=delta_raw,
        ci_low_pp_raw=ci_low_raw,
        ci_high_pp_raw=ci_high_raw,
        token_savings_pct_raw=tok_savings_raw,
    )


def render_non_inferiority_verdict(
    stats: NonInferiorityStats,
    margin_pp: float,
    min_token_savings_pct: float,
) -> Tuple[str, str]:
    """
    Strict Non-Inferiority decision rule using UNROUNDED raw floats:
      1. If CI_high < -margin_pp:
           FAIL_DEGRADATION_PROVEN (statistically proven worse than margin)
      2. Else if CI_low < -margin_pp:
           INCONCLUSIVE (cannot rule out degradation worse than -margin_pp)
      3. Else (CI_low >= -margin_pp -> Non-inferiority established!):
           - If token_savings_pct_raw < min_token_savings_pct:
               FAIL_INSUFFICIENT_TOKEN_SAVINGS
           - Else:
               PASS_NON_INFERIOR
    """
    neg_margin = -abs(margin_pp)
    ci_str = f"[{stats.ci_low_pp_raw:+.2f}, {stats.ci_high_pp_raw:+.2f}] pp"

    if stats.ci_high_pp_raw < neg_margin:
        return (
            "FAIL_DEGRADATION_PROVEN",
            f"Proven accuracy degradation worse than -{margin_pp:.2f} pp margin: "
            f"Delta={stats.delta_acc_pp_raw:+.2f} pp, 95% CI={ci_str}.",
        )

    if stats.ci_low_pp_raw < neg_margin:
        return (
            "INCONCLUSIVE",
            f"Evidence insufficient to rule out degradation worse than -{margin_pp:.2f} pp margin: "
            f"Delta={stats.delta_acc_pp_raw:+.2f} pp, 95% CI={ci_str} crosses -{margin_pp:.2f} pp.",
        )

    if stats.token_savings_pct_raw < min_token_savings_pct:
        return (
            "FAIL_INSUFFICIENT_TOKEN_SAVINGS",
            f"Non-inferiority established (95% CI={ci_str} >= -{margin_pp:.2f} pp), "
            f"but formatted-context token savings ({stats.token_savings_pct_raw:.2f}%) "
            f"< required {min_token_savings_pct:.2f}%.",
        )

    return (
        "PASS_NON_INFERIOR",
        f"Non-inferiority established (Delta={stats.delta_acc_pp_raw:+.2f} pp, 95% CI={ci_str} >= -{margin_pp:.2f} pp) "
        f"with {stats.token_savings_pct_raw:.2f}% formatted-context token savings.",
    )


def compare_per_question(
    baseline_recs: Sequence[QAPredictionRecord],
    treatment_recs: Sequence[QAPredictionRecord],
) -> Dict[str, Any]:
    b_map = {r.qid: r for r in baseline_recs}
    improved, degraded, unchanged = [], [], []
    for tr in treatment_recs:
        br = b_map[tr.qid]
        if tr.correct > br.correct:
            improved.append({"qid": tr.qid, "conv": tr.conversation_id, "q": tr.question, "base": br.pred_answer, "new": tr.pred_answer})
        elif tr.correct < br.correct:
            degraded.append({"qid": tr.qid, "conv": tr.conversation_id, "q": tr.question, "gold": tr.gold_answer, "base": br.pred_answer, "new": tr.pred_answer, "error_type": tr.error_type})
        else:
            unchanged.append(tr.qid)
    return {
        "n_improved": len(improved),
        "n_degraded": len(degraded),
        "n_unchanged": len(unchanged),
        "improved_examples": improved,
        "degraded_examples": degraded,
    }


# ---------------------------------------------------------------------------
# 5. Core Experiment Runner (Single Frozen Retrieval + Separate Ledgers + Dev Lock)
# ---------------------------------------------------------------------------

def parse_judge_response(text: str) -> Tuple[int, str]:
    """Accept a JSON object with a real boolean, optionally in a JSON fence."""
    text = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    try:
        parsed = json.loads(text)
    except (ValueError, TypeError):
        return 0, "parse_error"
    if not isinstance(parsed, dict) or type(parsed.get("correct")) is not bool:
        return 0, "parse_error"
    correct = int(parsed["correct"])
    return correct, str(parsed.get("error_type", "none" if correct else "other"))


def evaluate_qa_with_ledger(
    qa_items: Sequence[QAItem],
    context_nodes_per_q: Dict[str, Tuple[List[MemoryNode], int, bool]],
    backend: OpenAIModelBackend,
    ledger: CostLedger,
    tokenizer: RealTokenizer,
    qa_prompt_template: str,
    judge_prompt_template: str,
) -> List[QAPredictionRecord]:
    """
    Uses official MemForest QA & Judge prompt templates passed by the caller,
    logging QA generation into `ledger.system_qa_generation` and Judge grading
    into `ledger.eval_llm_judge` (strictly separate).
    """
    records: List[QAPredictionRecord] = []
    for item in qa_items:
        nodes, fb_cnt, top1_ov = context_nodes_per_q[item.qid]
        ctx_block = format_context_block(nodes)
        raw_t = sum(tokenizer.count(m.content) for m in nodes)
        fmt_t = tokenizer.count(ctx_block)

        qa_prompt = qa_prompt_template.format(context_block=ctx_block, question=item.question)
        full_t = tokenizer.count(qa_prompt)
        gen = backend.chat(qa_prompt, ledger, "system_qa_generation", max_tokens=96, temperature=0.0)
        f1, b1 = compute_f1_and_b1(gen.text, item.gold_answer)

        j_prompt = judge_prompt_template.format(question=item.question, gold_answer=item.gold_answer, pred_answer=gen.text)
        j_gen = backend.chat(j_prompt, ledger, "eval_llm_judge", max_tokens=64, temperature=0.0)

        correct, err_type = parse_judge_response(j_gen.text)

        records.append(
            QAPredictionRecord(
                qid=item.qid,
                conversation_id=item.conversation_id,
                question=item.question,
                gold_answer=item.gold_answer,
                pred_answer=gen.text,
                correct=correct,
                error_type=err_type,
                f1=f1,
                b1=b1,
                raw_memory_tokens=raw_t,
                formatted_context_tokens=fmt_t,
                full_prompt_tokens=full_t,
                api_prompt_tokens=gen.prompt_tokens,
                api_completion_tokens=gen.completion_tokens,
                fallback_count=fb_cnt,
                total_nodes_in_context=len(nodes),
                top1_budget_overflow=top1_ov,
            )
        )
    return records


def save_locked_dev_decision(
    out_path: str,
    manifest: ExperimentManifest,
    dev_convs: List[str],
    test_convs: List[str],
    selected_ratio: Optional[float],
    dev_sweep_summary: Dict[str, Any],
) -> None:
    payload = {
        "manifest": asdict(manifest),
        "dev_conversation_ids": dev_convs,
        "test_conversation_ids": test_convs,
        "locked_target_ratio": selected_ratio,
        "dev_sweep_summary": dev_sweep_summary,
    }
    with open(out_path, "x", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_locked_dev_decision(
    lock_path: str, test_items: Sequence[QAItem],
    expected_manifest: Optional[ExperimentManifest] = None,
    expected_dev_convs: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    with open(lock_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    dev_set = set(data["dev_conversation_ids"])
    test_set = {q.conversation_id for q in test_items}
    overlap = dev_set & test_set
    if overlap:
        raise RuntimeError(f"DATA LEAKAGE BLOCKED: Test items contain Dev conversations: {sorted(overlap)}")
    if test_set != set(data["test_conversation_ids"]):
        raise RuntimeError("Test conversation IDs differ from locked split.")
    if expected_dev_convs is not None and dev_set != set(expected_dev_convs):
        raise RuntimeError("Dev conversation IDs differ from locked split.")
    if expected_manifest is not None:
        expected = json.loads(json.dumps(asdict(expected_manifest)))
        if data["manifest"] != expected:
            raise RuntimeError("Current experiment manifest differs from locked Dev manifest.")
    ratio = data["locked_target_ratio"]
    if ratio is not None and (type(ratio) not in (int, float) or ratio not in data["manifest"]["dev_ratio_sweep"]):
        raise RuntimeError("Locked compression ratio is not in the registered Dev sweep.")
    return data

