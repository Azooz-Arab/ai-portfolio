"""Merge result CSVs, compute apples-to-apples 4-model CV vs. LLM failure rates,
identify joint breaking points, analyze LLM explanations, plot presentation-ready
charts, and simulate the empirical Hybrid CV-LLM architecture.

Expected columns: image_id, model, distortion, severity, ground_truth, prediction,
exact_match, cer, confidence   (plus optional `explanation` for `llm`)
"""
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SAUDI_PLATE_RE = re.compile(r"^[0-9]{1,4}[ABDEGHJKLNRSTUVXZ]{3}$")

MODEL_LABELS = {
    "classical": "Classical CV (Canny/Sobel + HOG-SVM)",
    "classical_sift": "Classical CV (SIFT-SVM)",
    "deep_cnn": "Deep CV (YOLOv8n + Custom CNN)",
    "deep_cv": "Deep CV (YOLOv8n + EasyOCR)",
    "llm": "Multimodal LLM (Gemini)",
}

MODEL_SHORT = {
    "classical": "Classical",
    "classical_sift": "Classical\n(SIFT)",
    "deep_cnn": "Deep CNN",
    "deep_cv": "EasyOCR",
    "llm": "LLM",
}

MODEL_COLORS = {
    "classical": "#E07A5F",
    "classical_sift": "#F2CC8F",
    "deep_cnn": "#3D405B",
    "deep_cv": "#2A9D8F",
    "llm": "#1D6FA5",
}

# Keywords expected in LLM failure explanations for each synthetic distortion
ARTIFACT_KEYWORDS = {
    "blur": ("blur", "soft", "out of focus", "unsharp", "fuzzy", "focus"),
    "motion_blur": ("motion", "blur", "streak", "smear", "moving", "horizontal"),
    "dark": ("dark", "underexpos", "low light", "dim", "shadow", "brightness", "lighting"),
    "overexposed": ("overexpos", "bright", "wash", "glare", "high exposure", "blown", "light"),
    "low_contrast": ("contrast", "faded", "washed", "low-contrast", "gray", "dull", "flat"),
    "low_res": ("low resolution", "pixel", "resolution", "blocky", "blur", "tiny", "small"),
    "occlusion": ("occlu", "block", "cover", "obscur", "black", "box", "rectangle", "bar", "obstruction"),
    "dirt": ("dirt", "mud", "spot", "blotch", "stain", "smudge", "brown", "circle", "obscur"),
    "scratches": ("scratch", "line", "crack", "streak", "mark", "noise", "artifact"),
    "fog": ("fog", "haze", "hazy", "mist", "cloudy", "contrast", "washed", "white"),
    "rain": ("rain", "streak", "line", "drop", "weather", "blur", "noise"),
    "noise": ("noise", "grain", "speckle", "static", "pixel", "distort"),
    "rotation": ("rotat", "tilt", "angle", "slant", "skew", "oriented"),
    "tilt": ("tilt", "angle", "perspective", "skew", "slant", "distort"),
    "different_angle": ("angle", "perspective", "tilt", "skew", "distort", "view"),
    "reflection": ("glare", "reflect", "bright", "flare", "streak", "wash", "light", "overexpos"),
    "uniform_bg": ("contrast", "faded", "gray", "grey", "washed", "dull", "haze", "uniform"),
}


def is_valid_saudi_plate(text: str) -> bool:
    """Saudi plates consist of 1-4 digits followed by 3 valid Saudi Latin letters."""
    clean = re.sub(r"[\s\-]", "", str(text or "")).upper()
    return bool(SAUDI_PLATE_RE.match(clean))


def load_results(pattern="results/*_results.csv"):
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No result CSVs matched {pattern}")
    dfs = [pd.read_csv(f) for f in files]
    df = pd.concat(dfs, ignore_index=True)
    df["prediction"] = df["prediction"].fillna("").astype(str)
    df["ground_truth"] = df["ground_truth"].fillna("").astype(str)
    df["exact_match"] = pd.to_numeric(df["exact_match"], errors="coerce").fillna(0).astype(int)
    df["cer"] = pd.to_numeric(df["cer"], errors="coerce").fillna(1.0).astype(float)
    df["confidence"] = pd.to_numeric(df["confidence"], errors="coerce").fillna(0.0).astype(float)
    if "explanation" in df.columns:
        df["explanation"] = df["explanation"].fillna("").astype(str)
    return df


def match_common_subset(df, anchor_model="llm"):
    """Filter all models to the exact (image_id, distortion, severity) keys evaluated by anchor_model.

    Ensures a fair apples-to-apples comparison when LLM evaluated a subset (e.g. 331 images)
    while local CV models evaluated the full test suite (2,030 images).
    """
    models = set(df["model"])
    if anchor_model not in models:
        return df.copy()
    anchor = df[df["model"] == anchor_model]
    keys = set(zip(anchor["image_id"], anchor["distortion"], anchor["severity"]))
    mask = [
        (iid, d, s) in keys
        for iid, d, s in zip(df["image_id"], df["distortion"], df["severity"])
    ]
    return df[mask].copy().reset_index(drop=True)


def summary(df):
    """Exact accuracy, mean CER and failure rate per model x distortion x severity."""
    g = df.groupby(["model", "distortion", "severity"]).agg(
        exact_accuracy=("exact_match", "mean"),
        mean_cer=("cer", "mean"),
        mean_confidence=("confidence", "mean"),
        n=("image_id", "count"),
    ).reset_index()
    g["failure_rate"] = 1.0 - g["exact_accuracy"]
    return g


def severity_overview(df):
    """Overall exact accuracy, mean CER and failure rate per model x severity."""
    order = {"original": 0, "mild": 1, "severe": 2}
    g = df.groupby(["model", "severity"]).agg(
        exact_accuracy=("exact_match", "mean"),
        mean_cer=("cer", "mean"),
        mean_confidence=("confidence", "mean"),
        n=("image_id", "count"),
    ).reset_index()
    g["failure_rate"] = 1.0 - g["exact_accuracy"]
    g["_ord"] = g["severity"].map(lambda s: order.get(s, 99))
    return g.sort_values(["model", "_ord"]).drop(columns="_ord").reset_index(drop=True)


def breaking_points(summ, threshold=0.5):
    """Distortions where EVERY model's failure rate is >= threshold (both CV and LLM break)."""
    piv = summ.pivot_table(index=["distortion", "severity"], columns="model", values="failure_rate")
    models = _ordered_models(list(piv.columns))
    piv = piv[models]
    bp = piv[(piv >= threshold).all(axis=1)]
    sort_col = "llm" if "llm" in bp.columns else bp.columns[0]
    return bp.sort_values(by=[sort_col] + [c for c in bp.columns if c != sort_col], ascending=False)


def summarize_llm_explanations(df_llm):
    """Quantify how accurately the LLM identifies the true synthetic degradation in its explanations."""
    if "explanation" not in df_llm.columns:
        return pd.DataFrame(), pd.DataFrame()
    work = df_llm.copy()
    work["explanation"] = work["explanation"].fillna("").astype(str)
    work["prediction"] = work["prediction"].fillna("").astype(str)
    sub = work[work["explanation"].str.strip() != ""].copy()
    if sub.empty:
        return pd.DataFrame(), pd.DataFrame()

    def _matched_artifact(row):
        dist = row["distortion"]
        if dist not in ARTIFACT_KEYWORDS:
            return np.nan
        exp = row["explanation"].lower()
        return int(any(kw in exp for kw in ARTIFACT_KEYWORDS[dist]))

    sub["artifact_identified"] = sub.apply(_matched_artifact, axis=1)
    dist_sub = sub.dropna(subset=["artifact_identified"]).copy()
    per_dist = dist_sub.groupby("distortion").agg(
        n_explained=("image_id", "count"),
        artifact_mention_rate=("artifact_identified", "mean"),
        llm_exact_accuracy=("exact_match", "mean"),
        llm_mean_cer=("cer", "mean"),
    ).reset_index().sort_values("artifact_mention_rate", ascending=False)

    # Pick one representative severe explanation per distortion for reports/notebooks
    samples = (
        sub[sub["severity"].isin(["severe", "original"])]
        .groupby("distortion", as_index=False)
        .first()[["image_id", "distortion", "severity", "ground_truth", "prediction", "exact_match", "cer", "explanation"]]
    )
    return per_dist, samples


def _ordered_models(cols):
    pref = ["classical", "classical_sift", "deep_cnn", "deep_cv", "llm"]
    return [m for m in pref if m in cols] + [m for m in cols if m not in pref]


def plot_comparison(summ, severity="severe", out="results/comparison_chart.png", subtitle_note=""):
    """Grouped bar chart of Exact Plate Accuracy by distortion for a given severity."""
    sub = summ[summ["severity"] == severity]
    piv = sub.pivot(index="distortion", columns="model", values="exact_accuracy")
    models = _ordered_models(list(piv.columns))
    piv = piv[models]
    sort_key = piv["llm"] if "llm" in piv.columns else piv.mean(axis=1)
    piv = piv.loc[sort_key.sort_values(ascending=False).index]

    fig, ax = plt.subplots(figsize=(14.5, 5.6))
    colors = [MODEL_COLORS.get(m, "#6C757D") for m in models]
    piv.rename(columns=MODEL_LABELS).plot(kind="bar", ax=ax, color=colors, width=0.80, edgecolor="white")
    ax.set_ylabel("Exact Plate Accuracy (EPA)", fontsize=11)
    ax.set_xlabel("Distortion Type", fontsize=11)
    note = f" — {subtitle_note}" if subtitle_note else ""
    ax.set_title(
        f"Saudi Plate Recognition Accuracy by Distortion ({severity.title()}{note})",
        fontsize=13, fontweight="bold",
    )
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=38, ha="right")
    ax.legend(frameon=True, loc="upper right", fontsize=9)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_cer_comparison(summ, severity="severe", out="results/cer_comparison_severe.png", subtitle_note=""):
    """Grouped bar chart of Mean Character Error Rate (CER) by distortion (lower is better)."""
    sub = summ[summ["severity"] == severity]
    piv = sub.pivot(index="distortion", columns="model", values="mean_cer")
    models = _ordered_models(list(piv.columns))
    piv = piv[models]
    sort_key = piv["llm"] if "llm" in piv.columns else piv.mean(axis=1)
    piv = piv.loc[sort_key.sort_values(ascending=True).index]

    fig, ax = plt.subplots(figsize=(14.5, 5.6))
    colors = [MODEL_COLORS.get(m, "#6C757D") for m in models]
    piv.rename(columns=MODEL_LABELS).plot(kind="bar", ax=ax, color=colors, width=0.80, edgecolor="white")
    ax.set_ylabel("Mean Character Error Rate (CER) — lower is better", fontsize=11)
    ax.set_xlabel("Distortion Type", fontsize=11)
    note = f" — {subtitle_note}" if subtitle_note else ""
    ax.set_title(
        f"Character Error Rate (CER) by Distortion ({severity.title()}{note})",
        fontsize=13, fontweight="bold",
    )
    ax.set_ylim(0, min(1.32, float(piv.max().max()) * 1.25 + 0.05))
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_xticklabels(ax.get_xticklabels(), rotation=38, ha="right")
    ax.legend(frameon=True, loc="upper left", ncol=2, fontsize=8.5)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_degradation_heatmap(summ, metric="exact_accuracy", out="results/degradation_heatmap.png", subtitle_note=""):
    """Heatmap of Exact Accuracy across all distortions for all models x (mild, severe)."""
    sub = summ[summ["severity"].isin(["mild", "severe"])].copy()
    piv = sub.pivot_table(index="distortion", columns=["model", "severity"], values=metric)
    models = _ordered_models(list({c[0] for c in piv.columns}))
    ordered_cols = [(m, s) for m in models for s in ("mild", "severe") if (m, s) in piv.columns]
    piv = piv[ordered_cols]
    # Sort so joint breaking points appear cleanly at the bottom
    if ("llm", "severe") in piv.columns:
        piv = piv.loc[piv[("llm", "severe")].add(piv.mean(axis=1) * 0.5).sort_values(ascending=False).index]
    else:
        piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    piv.columns = [f"{MODEL_SHORT.get(m, m)}\n({s})" for m, s in piv.columns]

    fig, ax = plt.subplots(figsize=(max(9.5, 1.35 * len(piv.columns)), 9.2))
    cmap = "YlGn" if metric == "exact_accuracy" else "YlOrRd"
    sns.heatmap(piv, annot=True, fmt=".2f", cmap=cmap, vmin=0.0, vmax=1.0, linewidths=0.5, ax=ax)
    note = f" ({subtitle_note})" if subtitle_note else ""
    title = (
        f"Exact Plate Accuracy Heatmap — All Models × Severity{note}"
        if metric == "exact_accuracy"
        else f"Mean CER Heatmap — All Models × Severity{note}"
    )
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Distortion Type", fontsize=11)
    ax.set_xlabel("")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_overall_severity(df, out="results/overall_severity_summary.png", subtitle_note=""):
    """Clean vs. Mild vs. Severe overall EPA and CER comparison across models."""
    ov = severity_overview(df)
    models = _ordered_models(list(ov["model"].unique()))
    sevs = [s for s in ("original", "mild", "severe") if s in set(ov["severity"])]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    for ax, metric, title, ylabel in [
        (axes[0], "exact_accuracy", "Overall Exact Plate Accuracy", "Exact Plate Accuracy (higher is better)"),
        (axes[1], "mean_cer", "Overall Mean Character Error Rate", "Mean CER (lower is better)"),
    ]:
        piv = ov.pivot(index="severity", columns="model", values=metric).reindex(sevs)[models]
        colors = [MODEL_COLORS.get(m, "#6C757D") for m in models]
        piv.rename(columns=MODEL_LABELS).plot(kind="bar", ax=ax, color=colors, width=0.76, edgecolor="white")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Severity Level")
        ax.set_ylim(0, 1.12)
        ax.grid(axis="y", linestyle="--", alpha=0.4)
        ax.set_xticklabels([s.title() for s in sevs], rotation=0)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f", fontsize=8, padding=2)
        ax.legend(fontsize=8.5, frameon=True, loc="upper right" if metric == "exact_accuracy" else "upper left")

    if subtitle_note:
        fig.suptitle(f"CV vs. Multimodal LLM Performance ({subtitle_note})", fontsize=13.5, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=180)
    plt.close(fig)
    return out


def plot_llm_vs_cv_gap(summ, severity="severe", out="results/llm_vs_cv_gap.png"):
    """Compare LLM vs. Best CV model per severe distortion to spotlight Joint Breaking Points."""
    sub = summ[summ["severity"] == severity]
    piv = sub.pivot(index="distortion", columns="model", values="exact_accuracy")
    if "llm" not in piv.columns:
        return None
    cv_cols = [c for c in piv.columns if c != "llm"]
    comp = pd.DataFrame({
        "Best CV": piv[cv_cols].max(axis=1),
        "Multimodal LLM": piv["llm"],
    })
    comp["Gap"] = comp["Multimodal LLM"] - comp["Best CV"]
    comp = comp.sort_values(["Multimodal LLM", "Best CV"], ascending=True)

    y = np.arange(len(comp))
    h = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 7.2))
    ax.barh(y - h / 2, comp["Best CV"] * 100, height=h, color="#2A9D8F", label="Best CV Model (Classical / CNN / EasyOCR)")
    ax.barh(y + h / 2, comp["Multimodal LLM"] * 100, height=h, color="#1D6FA5", label="Multimodal LLM (Gemini)")

    # Highlight joint breaking points where BOTH Best CV and LLM stay <= 50% accuracy
    for idx, (dist, row) in enumerate(comp.iterrows()):
        if row["Best CV"] < 0.5 and row["Multimodal LLM"] < 0.5:
            ax.axhspan(idx - 0.45, idx + 0.45, color="#E63946", alpha=0.10, zorder=0)
            ax.text(
                max(row["Best CV"], row["Multimodal LLM"]) * 100 + 2.0,
                idx,
                "JOINT BREAKING POINT",
                va="center", fontsize=8.5, fontweight="bold", color="#C1121F",
            )

    ax.set_yticks(y)
    ax.set_yticklabels(comp.index, fontsize=10)
    ax.set_xlabel("Exact Plate Accuracy (%)", fontsize=11)
    ax.set_xlim(0, 108)
    ax.set_title(
        f"Best CV vs. Multimodal LLM Under {severity.title()} Distortions (Joint Breaking Points Highlighted)",
        fontsize=12.5, fontweight="bold",
    )
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", frameon=True, fontsize=9.5)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=180)
    plt.close(fig)
    return out


# ---------- Hybrid CV-LLM Architecture & Routing Simulator (Abdulaziz) ----------
def should_escalate_to_llm(prediction, confidence, conf_thresh=0.75, require_valid_syntax=True):
    """Return (escalate: bool, reason: str) for a single CV plate prediction.

    Fast path handles high-confidence, syntactically valid Saudi plates locally (~15-30 ms).
    Uncertain, empty, or syntactically invalid outputs escalate to a Multimodal LLM.
    """
    pred = str(prediction or "").strip()
    if not pred:
        return True, "empty_or_no_detection"
    if float(confidence) < conf_thresh:
        return True, f"low_confidence<{conf_thresh:.2f}"
    if require_valid_syntax and not is_valid_saudi_plate(pred):
        return True, "invalid_saudi_syntax"
    return False, "fast_cv_accepted"


class HybridPlateRecognizer:
    """Two-stage Hybrid CV-LLM architecture: fast YOLO+OCR with confidence/syntax LLM fallback."""

    def __init__(self, detector, recognizer, llm_client=None, conf_thresh=0.75, require_valid_syntax=True):
        self.detector = detector
        self.recognizer = recognizer
        self.llm_client = llm_client
        self.conf_thresh = conf_thresh
        self.require_valid_syntax = require_valid_syntax

    def __call__(self, img, explain_on_fallback=True):
        crop = self.detector(img)
        if crop is None or crop.size == 0:
            pred, conf = "", 0.0
        else:
            pred, conf = self.recognizer(crop)

        escalate, reason = should_escalate_to_llm(
            pred, conf, conf_thresh=self.conf_thresh, require_valid_syntax=self.require_valid_syntax
        )
        if not escalate or self.llm_client is None:
            return {
                "prediction": pred,
                "confidence": float(conf),
                "source": "cv_fast_path" if not escalate else "cv_needs_llm",
                "reason": reason,
                "explanation": "",
            }

        target = crop if (crop is not None and crop.size > 0) else img
        llm_pred, llm_conf = self.llm_client.read_plate(target)
        explanation = self.llm_client.explain(target) if explain_on_fallback else ""
        return {
            "prediction": llm_pred,
            "confidence": float(llm_conf),
            "source": "llm_fallback",
            "reason": reason,
            "explanation": explanation,
        }


def evaluate_hybrid_routing(
    df_cv,
    thresholds=(0.3, 0.5, 0.65, 0.75, 0.85, 0.95),
    require_valid_syntax=True,
):
    """Evaluate hybrid routing quality on CV results (works with or without LLM CSV)."""
    valid_syntax = df_cv["prediction"].apply(is_valid_saudi_plate)
    is_err = df_cv["exact_match"] == 0
    rows = []
    for t in thresholds:
        use_cv = (df_cv["confidence"] >= t) & (df_cv["prediction"].str.len() > 0)
        if require_valid_syntax:
            use_cv = use_cv & valid_syntax
        escalate = ~use_cv
        n_fast = int(use_cv.sum())
        fast_acc = float(df_cv.loc[use_cv, "exact_match"].mean()) if n_fast > 0 else 1.0
        err_cap = float((escalate & is_err).sum() / max(1, int(is_err.sum())))
        oracle_acc = float((df_cv["exact_match"].where(use_cv, 1)).mean())
        rows.append({
            "threshold": t,
            "syntax_check": require_valid_syntax,
            "fast_path_fraction": round(float(use_cv.mean()), 4),
            "llm_call_fraction": round(float(escalate.mean()), 4),
            "fast_path_accuracy": round(fast_acc, 4),
            "error_capture_rate": round(err_cap, 4),
            "cv_only_accuracy": round(float(df_cv["exact_match"].mean()), 4),
            "oracle_upper_bound_acc": round(oracle_acc, 4),
        })
    return pd.DataFrame(rows)


def hybrid_threshold_sim(df_cv, df_llm, thresholds=(0.3, 0.5, 0.7, 0.9), require_valid_syntax=True):
    """Simulate hybrid: use CV prediction if confidence >= t (and valid syntax), else call LLM."""
    keys = ["image_id", "distortion", "severity"]
    m = df_cv.merge(df_llm, on=keys, suffixes=("_cv", "_llm"))
    valid_syntax = m["prediction_cv"].apply(is_valid_saudi_plate)
    cv_only_acc = float(m["exact_match_cv"].mean())
    llm_only_acc = float(m["exact_match_llm"].mean())
    rows = []
    for t in thresholds:
        use_cv = (m["confidence_cv"] >= t) & (m["prediction_cv"].str.len() > 0)
        if require_valid_syntax:
            use_cv = use_cv & valid_syntax
        correct = m["exact_match_cv"].where(use_cv, m["exact_match_llm"])
        cer_comb = m["cer_cv"].where(use_cv, m["cer_llm"])
        rows.append({
            "threshold": t,
            "accuracy": round(float(correct.mean()), 4),
            "mean_cer": round(float(cer_comb.mean()), 4),
            "llm_call_fraction": round(float(1.0 - use_cv.mean()), 4),
            "cost_saved_fraction": round(float(use_cv.mean()), 4),
            "cv_only_accuracy": round(cv_only_acc, 4),
            "llm_only_accuracy": round(llm_only_acc, 4),
        })
    return pd.DataFrame(rows)


def plot_hybrid_tradeoff(
    routing_all,
    sim_cnn=None,
    sim_easy=None,
    model_label="YOLOv8n + Custom CNN",
    out="results/hybrid_routing_tradeoff.png",
):
    """Plot empirical Hybrid CV-LLM accuracy vs. LLM call cost alongside CV fast-path reliability."""
    has_sim = sim_cnn is not None and len(sim_cnn) > 0
    ncols = 2 if has_sim else 1
    fig, axes = plt.subplots(1, ncols, figsize=(7.0 * ncols, 5.2))
    if ncols == 1:
        axes = [axes]

    # Left panel (when LLM data exists): actual empirical Hybrid CV+LLM Accuracy vs LLM call %
    if has_sim:
        ax0 = axes[0]
        ax0.plot(
            sim_cnn["llm_call_fraction"] * 100, sim_cnn["accuracy"] * 100,
            marker="o", linewidth=2.4, color="#3D405B", label="Hybrid: YOLOv8n+CNN → Gemini",
        )
        for i_r, (_, r) in enumerate(sim_cnn.iterrows()):
            dx, dy = (0, -14) if i_r == 0 else ((-12, 9) if i_r == 1 else (6, 8))
            ax0.annotate(
                f"t={r['threshold']:.2f}",
                (r["llm_call_fraction"] * 100, r["accuracy"] * 100),
                textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=8, color="#3D405B",
            )
        if sim_easy is not None and len(sim_easy) > 0:
            ax0.plot(
                sim_easy["llm_call_fraction"] * 100, sim_easy["accuracy"] * 100,
                marker="^", linewidth=2.2, linestyle="--", color="#2A9D8F", label="Hybrid: YOLOv8n+EasyOCR → Gemini",
            )
        llm_acc = float(sim_cnn["llm_only_accuracy"].iloc[0]) * 100
        cv_acc = float(sim_cnn["cv_only_accuracy"].iloc[0]) * 100
        ax0.axhline(llm_acc, color="#1D6FA5", linestyle=":", linewidth=1.8, label=f"LLM-Only Ceiling ({llm_acc:.1f}%)")
        ax0.axhline(cv_acc, color="#E07A5F", linestyle=":", linewidth=1.6, label=f"CNN-Only Baseline ({cv_acc:.1f}%)")
        ax0.set_xlabel("Images Escalated to Multimodal LLM (%)", fontsize=10.5)
        ax0.set_ylabel("Combined Exact Plate Accuracy (%)", fontsize=10.5)
        ax0.set_title("Empirical Hybrid Accuracy vs. LLM Cost (n=331 Matched)", fontsize=11.5, fontweight="bold")
        ax0.set_xlim(35, 102)
        ax0.set_ylim(15, 80)
        ax0.grid(True, linestyle="--", alpha=0.4)
        ax0.legend(frameon=True, loc="lower right", fontsize=8.5)

    # Right panel: CV Fast-Path Accuracy & Error Capture Rate across full 2,030-image CV set
    ax1 = axes[-1]
    x = routing_all["llm_call_fraction"] * 100
    ax1.plot(x, routing_all["fast_path_accuracy"] * 100, marker="o", linewidth=2.3,
             color="#2A9D8F", label="CV Fast-Path Exact Accuracy (%)")
    ax1.plot(x, routing_all["error_capture_rate"] * 100, marker="s", linewidth=2.3,
             color="#E07A5F", label="CV Errors Escalated to LLM (%)")
    for idx_r, (_, r) in enumerate(routing_all.iterrows()):
        dy = -14 if idx_r == 0 else 8
        ax1.annotate(
            f"t={r['threshold']:.2f}",
            (r["llm_call_fraction"] * 100, r["fast_path_accuracy"] * 100),
            textcoords="offset points", xytext=(0, dy), ha="center", fontsize=8,
        )
    ax1.set_xlim(max(0, float(x.min()) - 8), 102)
    ax1.set_ylim(0, 105)
    ax1.set_xlabel("Images Escalated to Multimodal LLM (%)", fontsize=10.5)
    ax1.set_ylabel("Percentage (%)", fontsize=10.5)
    ax1.set_title(f"CV Gate Reliability ({model_label}, Full n=2,030)", fontsize=11.5, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.4)
    ax1.legend(frameon=True, loc="lower right", fontsize=8.5)

    fig.suptitle("Proposed Two-Stage Hybrid CV–LLM Architecture Trade-offs", fontsize=13, fontweight="bold")
    plt.tight_layout()
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    plt.savefig(out, dpi=180)
    plt.close(fig)
    return out


def generate_all_outputs(pattern="results/*_results.csv"):
    """Load all available model result CSVs, export matched 4-model & full-CV tables and charts."""
    df_all = load_results(pattern)
    models_present = set(df_all["model"])

    # Save full CV summary (all 2,030 images per CV model)
    df_cv_only = df_all[df_all["model"] != "llm"]
    if not df_cv_only.empty:
        severity_overview(df_cv_only).to_csv("results/summary_full_cv_by_severity.csv", index=False)

    # Use matched subset when LLM is present so every chart compares the exact same images
    if "llm" in models_present:
        df_eval = match_common_subset(df_all, anchor_model="llm")
        n_matched = int((df_eval["model"] == "llm").sum())
        note = f"Matched n={n_matched} Images"
    else:
        df_eval = df_all
        note = "Full Test Set"

    summ = summary(df_eval)
    ov = severity_overview(df_eval)
    bp = breaking_points(summ, threshold=0.5)

    summ.to_csv("results/summary_by_condition.csv", index=False)
    ov.to_csv("results/summary_by_severity.csv", index=False)
    bp.to_csv("results/breaking_points.csv")

    plot_comparison(summ, severity="mild", out="results/comparison_chart_mild.png", subtitle_note=note)
    plot_comparison(summ, severity="severe", out="results/comparison_chart_severe.png", subtitle_note=note)
    plot_cer_comparison(summ, severity="severe", out="results/cer_comparison_severe.png", subtitle_note=note)
    plot_degradation_heatmap(summ, metric="exact_accuracy", out="results/degradation_heatmap.png", subtitle_note=note)
    plot_overall_severity(df_eval, out="results/overall_severity_summary.png", subtitle_note=note)

    if "llm" in models_present:
        plot_llm_vs_cv_gap(summ, severity="severe", out="results/llm_vs_cv_gap.png")
        df_llm_all = df_all[df_all["model"] == "llm"]
        exp_summary, exp_samples = summarize_llm_explanations(df_llm_all)
        if not exp_summary.empty:
            exp_summary.to_csv("results/llm_explanation_accuracy.csv", index=False)
            exp_samples.to_csv("results/llm_explanation_samples.csv", index=False)

    primary_cv = "deep_cnn" if "deep_cnn" in models_present else ("deep_cv" if "deep_cv" in models_present else None)
    if primary_cv is not None:
        df_cv_full = df_all[df_all["model"] == primary_cv]
        cnn_thresh = (0.50, 0.70, 0.80, 0.88, 0.93, 0.97)
        easy_thresh = (0.30, 0.50, 0.65, 0.75, 0.85, 0.95)
        thresholds = cnn_thresh if primary_cv == "deep_cnn" else easy_thresh
        routing_all = evaluate_hybrid_routing(df_cv_full, thresholds=thresholds)
        routing_all.to_csv("results/hybrid_routing_analysis.csv", index=False)

        sim_cnn = sim_easy = None
        if "llm" in models_present:
            df_llm = df_eval[df_eval["model"] == "llm"]
            if "deep_cnn" in models_present:
                sim_cnn = hybrid_threshold_sim(df_eval[df_eval["model"] == "deep_cnn"], df_llm, thresholds=cnn_thresh)
                sim_cnn.to_csv("results/hybrid_cv_llm_sim.csv", index=False)
            if "deep_cv" in models_present:
                sim_easy = hybrid_threshold_sim(df_eval[df_eval["model"] == "deep_cv"], df_llm, thresholds=easy_thresh)
                sim_easy.to_csv("results/hybrid_easyocr_llm_sim.csv", index=False)

        plot_hybrid_tradeoff(
            routing_all,
            sim_cnn=sim_cnn,
            sim_easy=sim_easy,
            model_label=MODEL_LABELS.get(primary_cv, primary_cv),
            out="results/hybrid_routing_tradeoff.png",
        )

    print(f"Matched 4-Model Severity Summary ({note}):\n", ov.to_string(index=False))
    print(f"\nJoint Breaking Points (ALL models failure_rate >= 0.50): {len(bp)} conditions")
    if len(bp) > 0:
        print(bp.round(3).to_string())
    return df_eval, summ, ov, bp


if __name__ == "__main__":
    generate_all_outputs()
