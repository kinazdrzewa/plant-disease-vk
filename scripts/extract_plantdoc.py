"""Wypakowuje train/ i test/ z pobranego repo PlantDoc, poprawiając nazwy niedozwolone w Windows.

python -m scripts.extract_plantdoc
"""
import re
import subprocess
from pathlib import Path, PurePosixPath

ROOT = Path("data/PlantDoc-Dataset")
EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def git(*args):
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True).stdout


def safe_name(name, sha):
    p = PurePosixPath(name)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", p.stem)[:50]
    return f"{stem}_{sha[:8]}{p.suffix.lower()}"


def main():
    if not (ROOT / ".git").is_dir():
        raise SystemExit(f"{ROOT} nie zawiera pobranego repozytorium (.git)")
    counts = {"train": 0, "test": 0}
    for entry in git("ls-tree", "-r", "-z", "HEAD").split(b"\0"):
        if not entry:
            continue
        info, path = entry.split(b"\t", 1)
        sha = info.split()[2].decode()
        parts = path.decode("utf-8", "replace").split("/")
        if len(parts) != 3 or parts[0] not in counts or parts[1] in (".", ".."):
            continue
        if PurePosixPath(parts[2]).suffix.lower() not in EXT:
            continue
        folder = ROOT / parts[0] / parts[1]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / safe_name(parts[2], sha)).write_bytes(git("cat-file", "blob", sha))
        counts[parts[0]] += 1
    print("wypakowano:", counts)


if __name__ == "__main__":
    main()
