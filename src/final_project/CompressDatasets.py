import argparse
import hashlib
import sys
import tarfile
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
ARCHIVE_PATH = DATA_DIR / "datasets.tar.gz"
DATASET_FILES = ("dictionary.json", "morphemepiece.tsv")


def sha256_bytes(stream) -> str:
  digest = hashlib.sha256()
  for chunk in iter(lambda: stream.read(1024 * 1024), b""):
    digest.update(chunk)
  return digest.hexdigest()


def archive_matches_local() -> bool:
  if not ARCHIVE_PATH.exists():
    return False
  try:
    with tarfile.open(ARCHIVE_PATH, "r:gz") as tar:
      members = {m.name: m for m in tar.getmembers() if m.isfile()}
      if set(members.keys()) != set(DATASET_FILES):
        return False
      for filename in DATASET_FILES:
        extracted = tar.extractfile(members[filename])
        if extracted is None:
          return False
        with (DATA_DIR / filename).open("rb") as local_file:
          if sha256_bytes(extracted) != sha256_bytes(local_file):
            return False
    return True
  except (tarfile.TarError, OSError):
    return False


def compress_datasets(force: bool = False) -> int:
  missing = [name for name in DATASET_FILES if not (DATA_DIR / name).exists()]
  if missing:
    print(f"Error: missing dataset file(s) in {DATA_DIR}: {', '.join(missing)}", file=sys.stderr)
    return 1

  if not force and archive_matches_local():
    print(f"{ARCHIVE_PATH.relative_to(DATA_DIR.parents[1])} is already up to date.")
    return 0

  tmp_path = ARCHIVE_PATH.with_suffix(".gz.tmp")
  try:
    with tarfile.open(tmp_path, "w:gz") as tar:
      for filename in DATASET_FILES:
        tar.add(DATA_DIR / filename, arcname=filename)
    tmp_path.replace(ARCHIVE_PATH)
  finally:
    if tmp_path.exists():
      tmp_path.unlink()

  raw_size = sum((DATA_DIR / name).stat().st_size for name in DATASET_FILES)
  compressed_size = ARCHIVE_PATH.stat().st_size
  print(
      f"Updated {ARCHIVE_PATH.relative_to(DATA_DIR.parents[1])} "
      f"({raw_size / (1024 * 1024):.2f} MB -> {compressed_size / (1024 * 1024):.2f} MB)"
  )
  return 0


def main() -> int:
  parser = argparse.ArgumentParser(
      description="Compress src/data/dictionary.json and src/data/morphemepiece.tsv into src/data/datasets.tar.gz."
  )
  parser.add_argument(
      "-f", "--force", action="store_true", help="Recompress even if archive contents already match local files."
  )
  args = parser.parse_args()
  return compress_datasets(force=args.force)


if __name__ == "__main__":
  raise SystemExit(main())
