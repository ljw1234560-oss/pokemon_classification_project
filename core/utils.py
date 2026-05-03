import os
import json
import csv
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int = 42):
    """
    Reproducibility를 위해 random seed를 고정한다.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device():
    """
    사용 가능한 device를 자동으로 선택한다.
    우선순위: CUDA > MPS > CPU
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dir(path: str):
    """
    폴더가 없으면 생성한다.
    """
    Path(path).mkdir(parents=True, exist_ok=True)


def save_json(data: dict, path: str):
    """
    dict를 json 파일로 저장한다.
    """
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str):
    """
    json 파일을 읽어서 dict로 반환한다.
    """
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def init_csv(path: str, header: list):
    """
    csv 파일을 새로 만들고 header를 기록한다.
    """
    ensure_dir(os.path.dirname(path))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)


def append_csv(path: str, row: list):
    """
    csv 파일에 한 줄을 추가한다.
    """
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def count_parameters(model):
    """
    전체 parameter 수와 trainable parameter 수를 반환한다.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def save_text(text: str, path: str):
    """
    문자열을 txt 파일로 저장한다.
    """
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)