import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import label_binarize


def compute_metrics(y_true, y_pred, y_score=None, num_classes=None):
    """Return dict with Acc, Prec, Recall, F1, ROC_AUC (macro).

    y_true: 1D array-like
    y_pred: 1D array-like
    y_score: 2D probability array (n_samples, n_classes) or None
    num_classes: int, required for ROC when y_score is None
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    res = {}
    res["accuracy"] = float(accuracy_score(y_true, y_pred))
    res["precision_macro"] = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    res["recall_macro"] = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    res["f1_macro"] = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    # ROC AUC (macro) for multiclass
    try:
        if y_score is None:
            # try to build a one-hot score using predicted labels (not ideal)
            if num_classes is None:
                raise ValueError("Provide y_score or num_classes for ROC AUC")
            y_score = label_binarize(y_pred, classes=list(range(num_classes)))
        else:
            y_score = np.asarray(y_score)

        y_true_bin = label_binarize(y_true, classes=list(range(y_score.shape[1])))
        res["roc_auc_macro"] = float(roc_auc_score(y_true_bin, y_score, average="macro", multi_class="ovr"))
    except Exception:
        res["roc_auc_macro"] = None

    return res
