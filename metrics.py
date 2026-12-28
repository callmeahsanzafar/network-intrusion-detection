"""Classification metrics computed from scratch (no sklearn needed)."""

from __future__ import annotations


def confusion_matrix(y_true: list[str], y_pred: list[str],
                     classes: list[str]) -> list[list[int]]:
    """Rows = true class, columns = predicted class, in `classes` order."""
    index = {c: i for i, c in enumerate(classes)}
    matrix = [[0] * len(classes) for _ in classes]
    for true, pred in zip(y_true, y_pred):
        matrix[index[true]][index[pred]] += 1
    return matrix


def classification_report(y_true: list[str], y_pred: list[str],
                          classes: list[str]) -> dict:
    """Per-class precision / recall / F1 / support, plus accuracy and
    macro averages. A class with no predictions gets precision 0.0
    (rather than a division-by-zero crash)."""
    matrix = confusion_matrix(y_true, y_pred, classes)
    per_class: dict[str, dict] = {}
    for i, cls in enumerate(classes):
        tp = matrix[i][i]
        fp = sum(matrix[r][i] for r in range(len(classes))) - tp
        fn = sum(matrix[i]) - tp
        support = sum(matrix[i])
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) > 0 else 0.0)
        per_class[cls] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }
    total = len(y_true)
    correct = sum(matrix[i][i] for i in range(len(classes)))
    accuracy = correct / total if total else 0.0
    macro = {
        key: sum(per_class[c][key] for c in classes) / len(classes)
        for key in ("precision", "recall", "f1")
    }
    return {
        "per_class": per_class,
        "macro_avg": macro,
        "accuracy": accuracy,
        "confusion_matrix": matrix,
        "classes": list(classes),
        "n_test": total,
    }


def format_report_text(report: dict) -> str:
    lines = []
    lines.append(f"{'class':<14}{'precision':>10}{'recall':>9}{'F1':>8}{'support':>9}")
    lines.append("-" * 50)
    for cls in report["classes"]:
        m = report["per_class"][cls]
        lines.append(f"{cls:<14}{m['precision']:>10.3f}{m['recall']:>9.3f}"
                     f"{m['f1']:>8.3f}{m['support']:>9d}")
    macro = report["macro_avg"]
    lines.append("-" * 50)
    lines.append(f"{'macro avg':<14}{macro['precision']:>10.3f}"
                 f"{macro['recall']:>9.3f}{macro['f1']:>8.3f}"
                 f"{report['n_test']:>9d}")
    lines.append(f"accuracy: {report['accuracy']:.4f} "
                 f"on {report['n_test']} held-out synthetic test flows")
    lines.append("")
    lines.append("Confusion matrix (rows = true, columns = predicted):")
    header = "true \\ pred".ljust(14) + "".join(c.rjust(13) for c in report["classes"])
    lines.append(header)
    for cls, row in zip(report["classes"], report["confusion_matrix"]):
        lines.append(cls.ljust(14) + "".join(str(v).rjust(13) for v in row))
    return "\n".join(lines)
