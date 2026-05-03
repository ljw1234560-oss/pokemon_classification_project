import numpy as np
import torch
from sklearn.metrics import confusion_matrix, classification_report


def accuracy_from_logits(logits, labels):
    """
    logits와 labels로부터 batch accuracy를 계산한다.
    """
    preds = torch.argmax(logits, dim=1)
    correct = (preds == labels).sum().item()
    total = labels.size(0)
    return correct / total


def get_predictions_from_logits(logits):
    """
    logits에서 예측 class index와 confidence를 반환한다.
    confidence는 softmax 기준 최대 확률이다.
    """
    probs = torch.softmax(logits, dim=1)
    confs, preds = torch.max(probs, dim=1)
    return preds, confs


def build_classification_report(y_true, y_pred, class_names):
    """
    sklearn classification report 문자열을 생성한다.
    """
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
    return report


def build_confusion_matrix(y_true, y_pred):
    """
    confusion matrix를 numpy array로 반환한다.
    """
    cm = confusion_matrix(y_true, y_pred)
    return cm


def summarize_predictions(image_paths, y_true, y_pred, confidences, class_names):
    """
    test_predictions.csv 저장에 사용할 row 목록을 만든다.

    반환 형식:
    [
        {
            "image_path": ...,
            "true_label_idx": ...,
            "true_label_name": ...,
            "pred_label_idx": ...,
            "pred_label_name": ...,
            "correct": ...,
            "confidence": ...
        },
        ...
    ]
    """
    rows = []

    for img_path, true_idx, pred_idx, conf in zip(image_paths, y_true, y_pred, confidences):
        rows.append({
            "image_path": img_path,
            "true_label_idx": int(true_idx),
            "true_label_name": class_names[int(true_idx)],
            "pred_label_idx": int(pred_idx),
            "pred_label_name": class_names[int(pred_idx)],
            "correct": int(true_idx == pred_idx),
            "confidence": float(conf)
        })

    return rows


def compute_per_class_accuracy(y_true, y_pred, class_names):
    """
    클래스별 accuracy를 dict 형태로 반환한다.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    results = {}
    for class_idx, class_name in enumerate(class_names):
        mask = (y_true == class_idx)
        total = mask.sum()

        if total == 0:
            acc = 0.0
        else:
            acc = (y_pred[mask] == y_true[mask]).mean()

        results[class_name] = {
            "class_idx": class_idx,
            "num_samples": int(total),
            "accuracy": float(acc)
        }

    return results