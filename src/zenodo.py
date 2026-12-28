from pathlib import Path, PurePosixPath
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import os
import re
import tarfile
import time
import urllib.request


ROOT = Path(__file__).resolve().parent.parent / "data"
BASE = "https://zenodo.org/api/records/19499423/files"
TARGETS = {
    "Sample1_cellbin_adjusted.h5ad",
    "Sample1_barcodeToPos.CellID.tsv.gz",
    "S1_PB.UMI_filtered.ED4.allinfo.gz",
}
ARCHIVES = [
    ("stereoseq_data_analysis.tar.gz", "d0348398ba2c6b25840fe37d09d745b8"),
    ("StereoSeq.barcodes.tar.gz", "edccf433de92afee3facb648676f533b"),
]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def download(name, checksum):
    dest = ROOT / name
    partial = ROOT / (name + ".partial")
    if dest.exists():
        if digest(dest) != checksum:
            raise ValueError(f"Existing archive checksum mismatch: {name}")
        return dest

    block = 128 * 1024**2
    url = f"{BASE}/{name}/content"

    def fetch(start, end, path=None):
        for attempt in range(5):
            offset = start + (path.stat().st_size if path and path.exists() else 0)
            if offset > end:
                return None
            request = urllib.request.Request(url, headers={"Range": f"bytes={offset}-{end}"})
            try:
                with urllib.request.urlopen(request, timeout=45) as response:
                    value = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", value)
                    if response.status != 206 or not match:
                        raise OSError(f"Unexpected range response: {response.status} {value}")
                    actual_start, actual_end, total = map(int, match.groups())
                    if actual_start != offset or actual_end != min(end, total - 1):
                        raise OSError(f"Unexpected byte offsets: {value}")
                    if path is None:
                        return total
                    with path.open("ab") as output:
                        while data := response.read(1024 * 1024):
                            output.write(data)
                    if path.stat().st_size != actual_end - start + 1:
                        raise OSError("Transfer stopped before the end of the requested range")
                return total
            except (OSError, HTTPException) as error:
                if attempt == 4:
                    raise
                print(f"Retrying {name} at {offset:,}: {error}", flush=True)
                time.sleep(5 * (attempt + 1))

    total = fetch(0, 0)
    chunks = ROOT / ("." + name + ".chunks")
    chunks.mkdir(exist_ok=True)
    partial.touch(exist_ok=True)
    start = partial.stat().st_size
    if start > total:
        raise ValueError(f"Partial archive is larger than source: {name}")

    def batch_fetch(start, end):
        path = chunks / f"{start}-{end}"
        fetch(start, end, path)
        print(f"Received {name} range {start:,}-{end:,}", flush=True)
        return path

    workers = 4
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while start < total:
            ranges = [(i, min(i + block - 1, total - 1))
                      for i in range(start, min(total, start + workers * block), block)]
            futures = [pool.submit(batch_fetch, low, high) for low, high in ranges]
            for (low, high), future in zip(ranges, futures):
                path = future.result()
                if path.stat().st_size != high - low + 1:
                    raise ValueError(f"Wrong chunk size: {path.name}")
                with path.open("rb") as source, partial.open("ab") as output:
                    while data := source.read(1024 * 1024):
                        output.write(data)
                path.unlink()
                start = high + 1
                print(f"{name}: {start:,} / {total:,} bytes", flush=True)

    if digest(partial) != checksum:
        raise ValueError(f"Archive checksum mismatch: {name}")
    os.replace(partial, dest)
    print(f"Verified MD5: {name}", flush=True)
    return dest


def extract(archive, pending):
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            filename = PurePosixPath(member.name).name
            if filename not in pending or not member.isfile():
                continue
            dest = ROOT / filename
            tmp = ROOT / (filename + ".partial")
            with tar.extractfile(member) as source, tmp.open("wb") as output:
                while data := source.read(1024 * 1024):
                    output.write(data)
            if tmp.stat().st_size != member.size:
                raise ValueError(f"Extracted file size mismatch: {filename}")
            os.replace(tmp, dest)
            pending.remove(filename)
            print(f"Extracted {filename}: {member.size:,} bytes", flush=True)
            if not pending:
                break


if __name__ == "__main__":
    missing = {name for name in TARGETS if not (ROOT / name).is_file()}
    for filename, checksum in ARCHIVES:
        if not missing:
            break
        extract(download(filename, checksum), missing)
    if missing:
        raise SystemExit("Sample 1 files not found: " + ", ".join(sorted(missing)))
