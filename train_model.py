import os
import argparse
from pathlib import Path
from typing import Any

from PIL import Image
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from core.utils import set_seed, get_device, ensure_dir
from core.engine import Trainer
from core.data import ensure_dataset

from models.m0 import build_m0
from models.m1 import build_m1
from models.m2 import build_m2
from models.m3 import build_m3
from models.m4 import build_m4
from models.m5 import build_m5
from models.m6 import build_m6
from models.m7 import build_m7
from models.m8 import build_m8


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def collect_samples(data_dir):
    data_dir = Path(data_dir)
    class_names = sorted([p.name for p in data_dir.iterdir() if p.is_dir()])

    samples = []
    for class_idx, class_name in enumerate(class_names):
        class_dir = data_dir / class_name
        for img_path in class_dir.iterdir():
            if img_path.suffix.lower() in IMG_EXTENSIONS:
                samples.append((str(img_path), class_idx))

    if len(samples) == 0:
        raise ValueError(f"No valid images found in: {data_dir}")

    return samples, class_names


class PokemonDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        image_path, label = self.samples[idx]
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label, image_path


def get_train_transform(image_size, use_augmentation=False, use_imagenet_norm=False):
    transform_list: list[Any] = []

    transform_list.append(transforms.Resize((image_size, image_size)))

    if use_augmentation:
        transform_list.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(10),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.05,
            ),
        ])

    transform_list.append(transforms.ToTensor())

    if use_imagenet_norm:
        transform_list.append(
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        )

    return transforms.Compose(transform_list)


def get_eval_transform(image_size, use_imagenet_norm=False):
    transform_list: list[Any] = []

    transform_list.append(transforms.Resize((image_size, image_size)))
    transform_list.append(transforms.ToTensor())

    if use_imagenet_norm:
        transform_list.append(
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        )

    return transforms.Compose(transform_list)

def build_dataloaders(
    data_dir,
    image_size,
    batch_size,
    num_workers,
    seed,
    use_augmentation=False,
    use_imagenet_norm=False,
):
    samples, class_names = collect_samples(data_dir)
    labels = [label for _, label in samples]

    train_samples, temp_samples = train_test_split(
        samples,
        test_size=0.30,
        random_state=seed,
        stratify=labels,
    )

    temp_labels = [label for _, label in temp_samples]
    val_samples, test_samples = train_test_split(
        temp_samples,
        test_size=0.50,
        random_state=seed,
        stratify=temp_labels,
    )

    train_transform = get_train_transform(
        image_size=image_size,
        use_augmentation=use_augmentation,
        use_imagenet_norm=use_imagenet_norm,
    )
    eval_transform = get_eval_transform(
        image_size=image_size,
        use_imagenet_norm=use_imagenet_norm,
    )

    train_dataset = PokemonDataset(train_samples, transform=train_transform)
    val_dataset = PokemonDataset(val_samples, transform=eval_transform)
    test_dataset = PokemonDataset(test_samples, transform=eval_transform)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    split_info = {
        "num_classes": len(class_names),
        "num_train": len(train_dataset),
        "num_val": len(val_dataset),
        "num_test": len(test_dataset),
        "class_names": class_names,
    }

    return train_loader, val_loader, test_loader, split_info


def get_experiment_setup(args):
    model_name = args.model_name.upper()

    setup = {
        "model_name": model_name,
        "use_augmentation": False,
        "use_imagenet_norm": False,
        "optimizer_name": "Adam",
        "weight_decay": 0.0,
        "scheduler_name": None,
        "label_smoothing": 0.0,
        "dropout_p": None,
        "pretrained": None,
        "freeze_backbone": None,
    }

    if model_name == "M0":
        pass

    elif model_name == "M1":
        pass

    elif model_name == "M2":
        setup["dropout_p"] = args.dropout_p

    elif model_name == "M3":
        setup["dropout_p"] = args.dropout_p

    elif model_name == "M4":
        setup["dropout_p"] = args.dropout_p
        setup["use_augmentation"] = True

    elif model_name == "M5":
        setup["dropout_p"] = args.dropout_p
        setup["use_augmentation"] = True
        setup["optimizer_name"] = "AdamW"
        setup["weight_decay"] = args.weight_decay

    elif model_name == "M6":
        setup["dropout_p"] = args.dropout_p
        setup["use_augmentation"] = True
        setup["optimizer_name"] = "AdamW"
        setup["weight_decay"] = args.weight_decay
        setup["scheduler_name"] = "cosine"

    elif model_name == "M7":
        setup["dropout_p"] = args.dropout_p
        setup["use_augmentation"] = True
        setup["optimizer_name"] = "AdamW"
        setup["weight_decay"] = args.weight_decay
        setup["scheduler_name"] = "cosine"
        setup["label_smoothing"] = args.label_smoothing

    elif model_name == "M8":
        setup["use_augmentation"] = True
        setup["use_imagenet_norm"] = True
        setup["optimizer_name"] = "AdamW"
        setup["weight_decay"] = args.weight_decay
        setup["scheduler_name"] = "cosine"
        setup["label_smoothing"] = args.label_smoothing
        setup["pretrained"] = not args.no_pretrained
        setup["freeze_backbone"] = args.freeze_backbone

    else:
        raise ValueError(f"Unsupported model_name: {model_name}")

    return setup


def build_model(setup, split_info, args):
    model_name = setup["model_name"]

    if model_name == "M0":
        return build_m0(
            num_classes=split_info["num_classes"],
            image_size=args.image_size,
        )

    elif model_name == "M1":
        return build_m1(
            num_classes=split_info["num_classes"],
            image_size=args.image_size,
        )

    elif model_name == "M2":
        return build_m2(
            num_classes=split_info["num_classes"],
            image_size=args.image_size,
            dropout_p=setup["dropout_p"],
        )

    elif model_name == "M3":
        return build_m3(
            num_classes=split_info["num_classes"],
            image_size=args.image_size,
            dropout_p=setup["dropout_p"],
        )

    elif model_name == "M4":
        return build_m4(
            num_classes=split_info["num_classes"],
            image_size=args.image_size,
            dropout_p=setup["dropout_p"],
        )

    elif model_name == "M5":
        return build_m5(
            num_classes=split_info["num_classes"],
            image_size=args.image_size,
            dropout_p=setup["dropout_p"],
        )

    elif model_name == "M6":
        return build_m6(
            num_classes=split_info["num_classes"],
            image_size=args.image_size,
            dropout_p=setup["dropout_p"],
        )

    elif model_name == "M7":
        return build_m7(
            num_classes=split_info["num_classes"],
            image_size=args.image_size,
            dropout_p=setup["dropout_p"],
        )

    elif model_name == "M8":
        return build_m8(
            num_classes=split_info["num_classes"],
            pretrained=setup["pretrained"],
            freeze_backbone=setup["freeze_backbone"],
        )

    else:
        raise ValueError(f"Unsupported model_name: {model_name}")


def build_optimizer(model, args, setup):
    if setup["optimizer_name"] == "Adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=args.lr,
            weight_decay=setup["weight_decay"],
        )

    elif setup["optimizer_name"] == "AdamW":
        return torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=setup["weight_decay"],
        )

    else:
        raise ValueError(f"Unsupported optimizer: {setup['optimizer_name']}")


def build_scheduler(optimizer, args, setup):
    if setup["scheduler_name"] is None:
        return None

    if setup["scheduler_name"] == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=args.epochs,
        )

    else:
        raise ValueError(f"Unsupported scheduler: {setup['scheduler_name']}")


def main(args):
    set_seed(args.seed)
    device = get_device()
    setup = get_experiment_setup(args)

    run_dir = os.path.join(args.output_root, setup["model_name"])
    ensure_dir(run_dir)

    print(f"[Info] Device: {device}")
    print(f"[Info] Run directory: {run_dir}")

    resolved_data_dir = ensure_dataset(
        data_dir=args.data_dir,
        download_data=args.download_data,
        dataset_handle=args.dataset_handle,
    )

    print(f"[Info] Resolved data directory: {resolved_data_dir}")

    train_loader, val_loader, test_loader, split_info = build_dataloaders(
        data_dir=resolved_data_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        use_augmentation=setup["use_augmentation"],
        use_imagenet_norm=setup["use_imagenet_norm"],
    )

    print("[Info] Dataset split")
    print(f"  num_classes: {split_info['num_classes']}")
    print(f"  train: {split_info['num_train']}")
    print(f"  val:   {split_info['num_val']}")
    print(f"  test:  {split_info['num_test']}")

    model = build_model(setup, split_info, args).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=setup["label_smoothing"])
    optimizer = build_optimizer(model, args, setup)
    scheduler = build_scheduler(optimizer, args, setup)

    config = {
        "model_name": setup["model_name"],
        "data_dir_input": args.data_dir,
        "resolved_data_dir": resolved_data_dir,
        "download_data": args.download_data,
        "dataset_handle": args.dataset_handle,
        "image_size": args.image_size,
        "batch_size": args.batch_size,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "num_workers": args.num_workers,
        "num_classes": split_info["num_classes"],
        "num_train": split_info["num_train"],
        "num_val": split_info["num_val"],
        "num_test": split_info["num_test"],
        "use_augmentation": setup["use_augmentation"],
        "use_imagenet_norm": setup["use_imagenet_norm"],
        "optimizer_name": setup["optimizer_name"],
        "weight_decay": setup["weight_decay"],
        "scheduler_name": setup["scheduler_name"],
        "label_smoothing": setup["label_smoothing"],
        "dropout_p": setup["dropout_p"],
        "pretrained": setup["pretrained"],
        "freeze_backbone": setup["freeze_backbone"],
    }

    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        run_dir=run_dir,
        class_names=split_info["class_names"],
    )

    fit_summary = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
    )

    test_summary = trainer.test(test_loader=test_loader)

    trainer.save_final_results(
        model_name=setup["model_name"],
        config=config,
        fit_summary=fit_summary,
        test_summary=test_summary,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--data_dir", type=str, default=None)
    parser.add_argument("--download_data", action="store_true")
    parser.add_argument(
        "--dataset_handle",
        type=str,
        default="lantian773030/pokemonclassification/versions/1",
    )

    parser.add_argument("--model_name", type=str, default="M0")
    parser.add_argument("--output_root", type=str, default="./runs")

    parser.add_argument("--image_size", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=1e-3)

    parser.add_argument("--dropout_p", type=float, default=0.3)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--label_smoothing", type=float, default=0.1)

    parser.add_argument("--no_pretrained", action="store_true")
    parser.add_argument("--freeze_backbone", action="store_true")

    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    main(args)