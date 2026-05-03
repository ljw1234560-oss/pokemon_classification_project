import os
import time
import csv
import torch

from core.utils import (
    ensure_dir,
    init_csv,
    append_csv,
    save_json,
    save_text,
    count_parameters,
)
from core.metrics import (
    get_predictions_from_logits,
    build_classification_report,
    build_confusion_matrix,
    summarize_predictions,
    compute_per_class_accuracy,
)
from core.plots import (
    plot_loss_curve,
    plot_accuracy_curve,
    plot_confusion_matrix,
)


def unpack_batch(batch):
    """
    DataLoader batch를 유연하게 처리한다.

    지원 형식:
    - (images, labels)
    - (images, labels, image_paths)
    """
    if len(batch) == 2:
        images, labels = batch
        image_paths = None
    elif len(batch) == 3:
        images, labels, image_paths = batch
    else:
        raise ValueError("Batch must be (images, labels) or (images, labels, image_paths)")
    return images, labels, image_paths


def run_one_epoch(model, loader, criterion, device, optimizer=None):
    """
    optimizer가 있으면 train mode, 없으면 eval mode로 동작한다.
    """
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in loader:
        images, labels, _ = unpack_batch(batch)
        images = images.to(device)
        labels = labels.to(device)

        if is_train:
            optimizer.zero_grad()

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)

            if is_train:
                loss.backward()
                optimizer.step()

        preds = torch.argmax(logits, dim=1)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (preds == labels).sum().item()
        total_samples += batch_size

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    return avg_loss, avg_acc


@torch.no_grad()
def evaluate_on_test(model, loader, criterion, device, class_names):
    """
    test set 전체 평가.
    classification_report, confusion matrix, prediction rows 생성까지 담당한다.
    """
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    all_true = []
    all_pred = []
    all_conf = []
    all_image_paths = []

    for batch in loader:
        images, labels, image_paths = unpack_batch(batch)
        images = images.to(device)
        labels = labels.to(device)

        logits = model(images)
        loss = criterion(logits, labels)

        preds, confs = get_predictions_from_logits(logits)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (preds == labels).sum().item()
        total_samples += batch_size

        all_true.extend(labels.cpu().numpy().tolist())
        all_pred.extend(preds.cpu().numpy().tolist())
        all_conf.extend(confs.cpu().numpy().tolist())

        if image_paths is None:
            all_image_paths.extend([""] * batch_size)
        else:
            all_image_paths.extend(list(image_paths))

    test_loss = total_loss / total_samples
    test_acc = total_correct / total_samples

    report = build_classification_report(all_true, all_pred, class_names)
    cm = build_confusion_matrix(all_true, all_pred)
    per_class_acc = compute_per_class_accuracy(all_true, all_pred, class_names)
    prediction_rows = summarize_predictions(
        all_image_paths, all_true, all_pred, all_conf, class_names
    )

    return {
        "test_loss": test_loss,
        "test_acc": test_acc,
        "y_true": all_true,
        "y_pred": all_pred,
        "confidences": all_conf,
        "classification_report": report,
        "confusion_matrix": cm,
        "per_class_accuracy": per_class_acc,
        "prediction_rows": prediction_rows,
    }


def save_prediction_csv(prediction_rows, save_path):
    ensure_dir(os.path.dirname(save_path))

    header = [
        "image_path",
        "true_label_idx",
        "true_label_name",
        "pred_label_idx",
        "pred_label_name",
        "correct",
        "confidence",
    ]

    with open(save_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        writer.writeheader()
        for row in prediction_rows:
            writer.writerow(row)


class Trainer:
    def __init__(
        self,
        model,
        criterion,
        optimizer,
        device,
        run_dir,
        class_names,
        scheduler=None,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.run_dir = run_dir
        self.class_names = class_names

        ensure_dir(self.run_dir)

        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
        }

        self.best_val_acc = -1.0
        self.best_epoch = -1

        self.epoch_log_path = os.path.join(self.run_dir, "epoch_log.csv")
        init_csv(
            self.epoch_log_path,
            ["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "lr", "epoch_time_sec"]
        )

    def fit(self, train_loader, val_loader, epochs):
        total_start = time.time()

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()

            train_loss, train_acc = run_one_epoch(
                self.model,
                train_loader,
                self.criterion,
                self.device,
                optimizer=self.optimizer,
            )

            val_loss, val_acc = run_one_epoch(
                self.model,
                val_loader,
                self.criterion,
                self.device,
                optimizer=None,
            )

            if self.scheduler is not None:
                # ReduceLROnPlateau 대응
                scheduler_name = self.scheduler.__class__.__name__.lower()
                if "reducelronplateau" in scheduler_name:
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            current_lr = self.optimizer.param_groups[0]["lr"]
            epoch_time = time.time() - epoch_start

            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)

            append_csv(
                self.epoch_log_path,
                [epoch, train_loss, train_acc, val_loss, val_acc, current_lr, epoch_time]
            )

            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_epoch = epoch
                torch.save(
                    self.model.state_dict(),
                    os.path.join(self.run_dir, "best.pt")
                )

            print(
                f"Epoch [{epoch}/{epochs}] | "
                f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} | "
                f"LR: {current_lr:.6f}"
            )

        total_train_time = time.time() - total_start

        torch.save(
            self.model.state_dict(),
            os.path.join(self.run_dir, "last.pt")
        )

        plot_loss_curve(
            self.history["train_loss"],
            self.history["val_loss"],
            os.path.join(self.run_dir, "loss_curve.png"),
            title="Loss Curve",
        )

        plot_accuracy_curve(
            self.history["train_acc"],
            self.history["val_acc"],
            os.path.join(self.run_dir, "accuracy_curve.png"),
            title="Accuracy Curve",
        )

        return {
            "best_val_acc": self.best_val_acc,
            "best_epoch": self.best_epoch,
            "train_time_sec": total_train_time,
        }

    def test(self, test_loader):
        best_path = os.path.join(self.run_dir, "best.pt")
        self.model.load_state_dict(torch.load(best_path, map_location=self.device))

        results = evaluate_on_test(
            self.model,
            test_loader,
            self.criterion,
            self.device,
            self.class_names,
        )

        save_text(
            results["classification_report"],
            os.path.join(self.run_dir, "classification_report.txt")
        )

        plot_confusion_matrix(
            results["confusion_matrix"],
            os.path.join(self.run_dir, "confusion_matrix.png"),
            title="Confusion Matrix",
        )

        save_prediction_csv(
            results["prediction_rows"],
            os.path.join(self.run_dir, "test_predictions.csv")
        )

        save_json(
            results["per_class_accuracy"],
            os.path.join(self.run_dir, "per_class_accuracy.json")
        )

        return results

    def save_final_results(self, model_name, config, fit_summary, test_summary):
        total_params, trainable_params = count_parameters(self.model)

        final_results = {
            "model_name": model_name,
            "best_epoch": fit_summary["best_epoch"],
            "best_val_acc": fit_summary["best_val_acc"],
            "test_loss": test_summary["test_loss"],
            "test_acc": test_summary["test_acc"],
            "total_params": total_params,
            "trainable_params": trainable_params,
            "train_time_sec": fit_summary["train_time_sec"],
        }

        save_json(config, os.path.join(self.run_dir, "config.json"))
        save_json(final_results, os.path.join(self.run_dir, "results.json"))

        print("[Done] Final results saved to:", self.run_dir)
        return final_results