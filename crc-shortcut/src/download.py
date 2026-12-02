from __future__ import annotations

import argparse
import hashlib
import shutil
import urllib.request
import zipfile
from pathlib import Path

ARCHIVES = {
    "nct_train": {
        "url": "https://zenodo.org/records/1214456/files/NCT-CRC-HE-100K.zip",
        "dest": "data/raw/NCT-CRC-HE-100K.zip",
        "extract_to": "data/raw/NCT-CRC-HE-100K",
        "note": "100,000 patches, 9 classes, 86 patients, ~8 GB",
    },
    "nct_external": {
        "url": "https://zenodo.org/records/1214456/files/CRC-VAL-HE-7K.zip",
        "dest": "data/raw/CRC-VAL-HE-7K.zip",
        "extract_to": "data/raw/CRC-VAL-HE-7K",
        "note": "7,180 patches, 50 DIFFERENT patients - the held-out cohort",
    },
    "crc5000": {
        "url": "https://zenodo.org/records/53169/files/Kather_texture_2016_image_tiles_5000.zip",
        "dest": "data/raw/Kather_texture_2016_image_tiles_5000.zip",
        "extract_to": "data/raw/Kather_texture_2016_image_tiles_5000",
        "note": "5,000 tiles, 8 classes, separate 2016 cohort - DATASET B",
    },
}


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[skip] {dest} already present")
        return
    print(f"[get ] {url}\n       -> {dest}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.rename(dest)


def extract(archive: Path, out_dir: Path, delete_archive: bool = False) -> None:
    if out_dir.exists() and any(out_dir.iterdir()):
        print(f"[skip] {out_dir} already extracted")
    else:
        print(f"[open] {archive} -> {out_dir}")
        out_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as z:
            z.extractall(out_dir)

    if delete_archive and archive.exists():
        mb = archive.stat().st_size / 1e6
        archive.unlink()
        print(f"[free] removed {archive.name} (+{mb:,.0f} MB; checksum kept)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Download and extract both cohorts.")
    ap.add_argument("--which", nargs="*", default=list(ARCHIVES),
                    choices=list(ARCHIVES), help="subset to fetch")
    ap.add_argument("--root", default=".", help="project root")
    ap.add_argument("--checksums", default="data/checksums.txt")
    ap.add_argument("--delete-archives", action="store_true",
                    help="Delete each .zip once extracted. Halves disk use; the "
                         "SHA-256 is recorded first, so provenance is unaffected.")
    args = ap.parse_args()

    root = Path(args.root)
    lines = []
    for key in args.which:
        spec = ARCHIVES[key]
        print(f"\n=== {key}: {spec['note']}")
        dest = root / spec["dest"]
        download(spec["url"], dest)
        digest = sha256(dest)
        lines.append(f"{digest}  {spec['dest']}")
        print(f"[sha ] {digest}")
        extract(dest, root / spec["extract_to"], delete_archive=args.delete_archives)

    cks = root / args.checksums
    cks.parent.mkdir(parents=True, exist_ok=True)
    # Append rather than overwrite: cohorts are often fetched in separate runs.
    existing = cks.read_text().splitlines() if cks.exists() else []
    merged = {ln.split("  ", 1)[1]: ln for ln in existing if "  " in ln}
    for ln in lines:
        merged[ln.split("  ", 1)[1]] = ln
    cks.write_text("\n".join(merged[k] for k in sorted(merged)) + "\n")
    print(f"\n[saved] {cks}")
    print("\nRecord these checksums in the report: they pin the exact data version.")


if __name__ == "__main__":
    main()
