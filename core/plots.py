import os
import numpy as np
import matplotlib.pyplot as plt


def plot_loss_curve(train_losses, val_losses, save_path, title="Loss Curve"):
    """
    train / val loss curve를 저장한다.
    """
    epochs = range(1, len(train_losses) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_losses, label="Train Loss")
    plt.plot(epochs, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_accuracy_curve(train_accs, val_accs, save_path, title="Accuracy Curve"):
    """
    train / val accuracy curve를 저장한다.
    """
    epochs = range(1, len(train_accs) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_accs, label="Train Accuracy")
    plt.plot(epochs, val_accs, label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()


def plot_confusion_matrix(cm, save_path, title="Confusion Matrix"):
    """
    confusion matrix를 이미지로 저장한다.
    클래스 수가 많아도 일단 전체 matrix를 그대로 저장한다.
    """
    plt.figure(figsize=(12, 10))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()