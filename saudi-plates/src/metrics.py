"""Evaluation metrics: Exact Plate Accuracy and Character Error Rate."""
import re


def normalize(text: str) -> str:
    """Uppercase and drop spaces/dashes so '1234 ABC' == '1234ABC'."""
    return re.sub(r"[\s\-]", "", (text or "")).upper()


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(pred: str, truth: str) -> float:
    """Character Error Rate for one plate: edit distance / length of truth."""
    pred, truth = normalize(pred), normalize(truth)
    if not truth:
        return 0.0 if not pred else 1.0
    return edit_distance(pred, truth) / len(truth)


def exact_match(pred: str, truth: str) -> bool:
    return normalize(pred) == normalize(truth)


def exact_plate_accuracy(preds, truths) -> float:
    pairs = list(zip(preds, truths))
    return sum(exact_match(p, t) for p, t in pairs) / len(pairs) if pairs else 0.0


def mean_cer(preds, truths) -> float:
    pairs = list(zip(preds, truths))
    return sum(cer(p, t) for p, t in pairs) / len(pairs) if pairs else 0.0


if __name__ == "__main__":
    assert cer("1234ABC", "1234ABC") == 0
    assert exact_match("1234 abc", "1234ABC")
    assert abs(cer("1234ABD", "1234ABC") - 1 / 7) < 1e-9
    print("metrics OK")
