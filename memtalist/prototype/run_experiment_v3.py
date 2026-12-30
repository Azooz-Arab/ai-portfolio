"""
CLI Runner for Official MemForest Core Experiment (Dev Lock -> Held-Out Test)
=============================================================================
Usage on your local machine (after cloning official MemForest):
  1. git clone https://github.com/Celina-love-sweet/MemForest ./MemForest_official
  2. Export frozen official MemForest + AGPR retrieved nodes per question into JSON:
       {
         "qa_items": [{"qid": "...", "conversation_id": "...", "question": "...", "gold_answer": "..."}],
         "frozen_agpr_retrievals": {
           "<qid>": [{"node_id": "...", "content": "...", "timestamp": 1.0, "timestamp_label": "..."}]
         }
       }
  3. Run Dev sweep & lock config:
       python3 run_experiment_v3.py --stage dev \
         --official-repo ./MemForest_official \
         --input-json ./official_memforest_agpr_dump.json \
         --lock-file ./locked_dev_config.json
  4. Run Held-Out Test ONCE using the locked config:
       python3 run_experiment_v3.py --stage test \
         --official-repo ./MemForest_official \
         --input-json ./official_memforest_agpr_dump.json \
         --lock-file ./locked_dev_config.json \
         --out-report ./final_test_report.json
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from typing import Any, Dict, List, Tuple

from eval_protocol_v3 import (
    ExperimentManifest,
    QAItem,
    compare_per_question,
    evaluate_qa_with_ledger,
    load_locked_dev_decision,
    paired_cluster_bootstrap_ci,
    render_non_inferiority_verdict,
    resolve_official_commit_hash,
    save_locked_dev_decision,
    split_conversations_dev_test,
)
from token_aware_memforest_v3 import (
    CompressionCache,
    CostLedger,
    MemoryNode,
    OpenAIModelBackend,
    RealTokenizer,
    SafeCompressionGate,
    compress_post_agpr_nodes,
)


# Replace these with the exact prompt templates imported from your cloned MemForest repo
DEFAULT_QA_PROMPT = """Answer the question concisely using ONLY the retrieved memories below. If the memories do not contain the answer, say "I don't know."

Retrieved Memories:
{context_block}

Question: {question}
Answer:"""

DEFAULT_JUDGE_PROMPT = """You are an impartial QA evaluator. Compare the Predicted Answer to the Gold Answer for the given Question.
Respond with ONLY a JSON object: {{"correct": true/false, "error_type": "none|entity_swap|negation|numeric|temporal|omission|other"}}

Question: {question}
Gold Answer: {gold_answer}
Predicted Answer: {pred_answer}"""


def load_frozen_official_dump(path: str) -> Tuple[List[QAItem], Dict[str, List[MemoryNode]]]:
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    qa_items = [QAItem(**item) for item in raw["qa_items"]]
    frozen: Dict[str, List[MemoryNode]] = {}
    for qid, node_list in raw["frozen_agpr_retrievals"].items():
        frozen[qid] = [MemoryNode(**n) for n in node_list]
    return qa_items, frozen


def run_core_stage(
    stage: str,
    official_repo: str,
    input_json: str,
    lock_file: str,
    out_report: str,
    chat_model: str,
    margin_pp: float,
    min_savings_pct: float,
) -> None:
    commit_sha = resolve_official_commit_hash(official_repo)
    manifest = ExperimentManifest(
        official_memforest_repo="https://github.com/Celina-love-sweet/MemForest",
        official_commit_hash=commit_sha,
        baseline_label="OFFICIAL_MEMFOREST_BASELINE",
        dataset_name=input_json,
        chat_model=chat_model,
        non_inferiority_margin_pp=margin_pp,
        min_required_token_savings_pct=min_savings_pct,
    )

    qa_items, frozen_retrievals = load_frozen_official_dump(input_json)
    dev_items, test_items, dev_convs, test_convs = split_conversations_dev_test(
        qa_items, dev_fraction=manifest.dev_fraction, seed=manifest.seed
    )

    if stage == "dev" and os.path.exists(lock_file):
        raise FileExistsError(f"Refusing to overwrite existing Dev lock: {lock_file}")
    locked = None
    if stage == "test":
        locked = load_locked_dev_decision(lock_file, test_items, manifest, dev_convs)
    tokenizer = RealTokenizer(model=chat_model)
    backend = OpenAIModelBackend(chat_model=chat_model)

    if stage == "dev":
        # Baseline evaluated ONCE on Dev with its own isolated CostLedger
        base_ledger = CostLedger("dev_baseline_official")
        base_ctx = {q.qid: (frozen_retrievals[q.qid], 0, False) for q in dev_items}
        base_recs = evaluate_qa_with_ledger(
            dev_items, base_ctx, backend, base_ledger, tokenizer, DEFAULT_QA_PROMPT, DEFAULT_JUDGE_PROMPT
        )

        sweep_summary: Dict[str, Any] = {}
        best_ratio = None
        best_savings = -1.0

        for ratio in manifest.dev_ratio_sweep:
            cond_name = f"dev_post_agpr_ratio_{ratio:.2f}"
            ledger = CostLedger(cond_name)
            cache = CompressionCache()
            gate = SafeCompressionGate(token_counter=tokenizer.count, min_token_gain=0.15)
            comp_ctx = {}
            for q in dev_items:
                c_nodes, decs = compress_post_agpr_nodes(
                    frozen_retrievals[q.qid], backend, ledger, gate, tokenizer.count, target_ratio=ratio, cache=cache
                )
                comp_ctx[q.qid] = (c_nodes, sum(1 for d in decs if d.used_fallback), False)

            recs = evaluate_qa_with_ledger(
                dev_items, comp_ctx, backend, ledger, tokenizer, DEFAULT_QA_PROMPT, DEFAULT_JUDGE_PROMPT
            )
            stats = paired_cluster_bootstrap_ci(base_recs, recs, seed=manifest.seed)
            code, msg = render_non_inferiority_verdict(stats, margin_pp, min_savings_pct)
            sweep_summary[f"{ratio:.2f}"] = {
                "verdict": code,
                "message": msg,
                "stats": asdict(stats),
                "cost": ledger.summary(),
            }
            if code == "PASS_NON_INFERIOR" and stats.token_savings_pct_raw > best_savings:
                best_savings = stats.token_savings_pct_raw
                best_ratio = ratio

        save_locked_dev_decision(lock_file, manifest, dev_convs, test_convs, best_ratio, sweep_summary)
        print(f"Dev sweep complete. Locked target_ratio={best_ratio} -> {lock_file}")
        return

    # stage == "test": evaluate ONCE using locked Dev config
    assert locked is not None
    ratio = locked["locked_target_ratio"]
    if ratio is None:
        report = {
            "verdict": "STOPPED_NO_VALID_DEV_RATIO",
            "message": "No compression ratio passed Dev non-inferiority & token-savings gates. Test not run.",
            "locked_config": locked,
        }
        with open(out_report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print("Stopped: No valid ratio passed Dev gates.")
        return

    base_ledger = CostLedger("test_baseline_official")
    base_ctx = {q.qid: (frozen_retrievals[q.qid], 0, False) for q in test_items}
    base_recs = evaluate_qa_with_ledger(
        test_items, base_ctx, backend, base_ledger, tokenizer, DEFAULT_QA_PROMPT, DEFAULT_JUDGE_PROMPT
    )

    treat_ledger = CostLedger(f"test_post_agpr_ratio_{ratio:.2f}")
    cache = CompressionCache()
    gate = SafeCompressionGate(token_counter=tokenizer.count, min_token_gain=0.15)
    comp_ctx = {}
    for q in test_items:
        c_nodes, decs = compress_post_agpr_nodes(
            frozen_retrievals[q.qid], backend, treat_ledger, gate, tokenizer.count, target_ratio=ratio, cache=cache
        )
        comp_ctx[q.qid] = (c_nodes, sum(1 for d in decs if d.used_fallback), False)

    treat_recs = evaluate_qa_with_ledger(
        test_items, comp_ctx, backend, treat_ledger, tokenizer, DEFAULT_QA_PROMPT, DEFAULT_JUDGE_PROMPT
    )
    stats = paired_cluster_bootstrap_ci(base_recs, treat_recs, seed=manifest.seed)
    code, msg = render_non_inferiority_verdict(stats, margin_pp, min_savings_pct)
    diff = compare_per_question(base_recs, treat_recs)

    report = {
        "manifest": asdict(manifest),
        "locked_ratio": ratio,
        "verdict": code,
        "verdict_message": msg,
        "stats": asdict(stats),
        "baseline_cost": base_ledger.summary(),
        "treatment_cost": treat_ledger.summary(),
        "per_question_diff": diff,
    }
    with open(out_report, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Held-out Test complete. Verdict={code} -> {out_report}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Official MemForest Core Post-AGPR Experiment Runner (v3)")
    parser.add_argument("--stage", choices=["dev", "test"], required=True)
    parser.add_argument("--official-repo", required=True)
    parser.add_argument("--input-json", required=True)
    parser.add_argument("--lock-file", default="locked_dev_config.json")
    parser.add_argument("--out-report", default="final_test_report.json")
    parser.add_argument("--chat-model", default="gpt-4o-mini")
    parser.add_argument("--margin-pp", type=float, default=1.5)
    parser.add_argument("--min-savings-pct", type=float, default=15.0)
    args = parser.parse_args()
    run_core_stage(
        args.stage, args.official_repo, args.input_json, args.lock_file,
        args.out_report, args.chat_model, args.margin_pp, args.min_savings_pct,
    )

