import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen


DATA = Path(__file__).resolve().parents[1] / "data"


def file_hash(path, algorithm):
    digest = hashlib.new(algorithm)
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_archive(archive, source):
    if file_hash(archive, "md5") != source["md5"]:
        raise ValueError(f"Контрольная сумма MD5 не совпала для {archive.name}")
    expected_sha = source.get("sha256")
    if expected_sha and file_hash(archive, "sha256") != expected_sha:
        raise ValueError(f"Контрольная сумма SHA-256 не совпала для {archive.name}")


def main():
    source = json.loads((DATA / "source.json").read_text(encoding="utf-8"))
    archive = DATA / "scifact.zip"
    if archive.exists():
        check_archive(archive, source)
        print("Проверен локальный архив:", archive)
        return

    partial = archive.with_suffix(".zip.part")
    try:
        with urlopen(source["url"], timeout=45) as response, partial.open("wb") as target:
            shutil.copyfileobj(response, target)
        check_archive(partial, source)
        partial.replace(archive)
    finally:
        partial.unlink(missing_ok=True)
    print("Скачан и проверен архив:", archive)


if __name__ == "__main__":
    main()
