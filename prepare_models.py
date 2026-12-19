import os
import shutil
from pathlib import Path


os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from faster_whisper.utils import download_model


def main() -> None:
    target = Path("models") / "medium"
    required = ("config.json", "model.bin", "tokenizer.json", "vocabulary.txt")
    if all((target / name).is_file() for name in required):
        print(f"Модель уже подготовлена: {target}")
        return
    path = Path(download_model("medium", output_dir=str(target)))
    missing = [name for name in required if not (path / name).is_file()]
    if missing:
        raise RuntimeError(f"В модели отсутствуют файлы: {', '.join(missing)}")
    cache = path / ".cache"
    if cache.exists():
        shutil.rmtree(cache)
    print(f"Модель подготовлена: {path}")


if __name__ == "__main__":
    main()
