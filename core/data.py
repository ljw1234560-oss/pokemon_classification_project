from pathlib import Path


IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def has_image_files(path: Path) -> bool:
    return any(
        child.is_file() and child.suffix.lower() in IMG_EXTENSIONS
        for child in path.iterdir()
    )


def is_valid_dataset_dir(data_dir: str | Path) -> bool:
    """
    데이터셋 폴더가 실제로 class subfolder 구조를 가지는지 확인한다.
    각 class 폴더 안에 실제 이미지 파일이 하나 이상 있어야 한다.
    """
    path = Path(data_dir)

    if not path.exists() or not path.is_dir():
        return False

    subdirs = [p for p in path.iterdir() if p.is_dir()]
    if not subdirs:
        return False

    return any(has_image_files(subdir) for subdir in subdirs)


def find_dataset_root(download_path: str | Path) -> str:
    """
    kagglehub가 반환한 경로 아래에서 실제 class 폴더들이 있는 root를 찾는다.
    보통은 download_path 자체가 root지만, 한 단계 안쪽일 수도 있어서 같이 검사한다.
    """
    root = Path(download_path)

    if is_valid_dataset_dir(root):
        return str(root)

    for child in root.iterdir():
        if child.is_dir() and is_valid_dataset_dir(child):
            return str(child)

    raise FileNotFoundError(
        f"Downloaded path exists, but no valid dataset root was found under: {root}"
    )


def ensure_dataset(
    data_dir: str | None = None,
    download_data: bool = False,
    dataset_handle: str = "lantian773030/pokemonclassification/versions/1",
) -> str:
    """
    우선순위:
    1) 사용자가 준 data_dir가 유효하면 그대로 사용
    2) 아니고 download_data=True면 kagglehub로 다운로드
    3) 아니면 에러
    """
    if data_dir is not None and is_valid_dataset_dir(data_dir):
        print(f"[Info] Using existing dataset directory: {data_dir}")
        return data_dir

    if not download_data:
        raise FileNotFoundError(
            "Dataset directory was not found. "
            "Pass a valid --data_dir or enable --download_data."
        )

    try:
        import kagglehub
    except ImportError as e:
        raise ImportError(
            "kagglehub is not installed. Install it first with: pip install kagglehub"
        ) from e

    print(f"[Info] Downloading dataset from Kaggle: {dataset_handle}")
    download_path = kagglehub.dataset_download(dataset_handle)
    print(f"[Info] KaggleHub returned path: {download_path}")

    dataset_root = find_dataset_root(download_path)
    print(f"[Info] Resolved dataset root: {dataset_root}")

    return dataset_root