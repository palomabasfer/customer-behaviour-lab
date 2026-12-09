"""Download and verify UCI Online Retail II (checksums recorded at first download)."""

from __future__ import annotations

import hashlib
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ZIP_SHA256 = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"
XLSX = "online_retail_II.xlsx"
XLSX_SHA256 = "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_retail(root: str | Path) -> Path:
    root = Path(root)
    xlsx = root / XLSX
    if not xlsx.exists():
        root.mkdir(parents=True, exist_ok=True)
        archive, partial = root / "retail.zip", root / "retail.zip.part"
        urllib.request.urlretrieve(URL, partial)
        partial.replace(archive)
        if sha256(archive) != ZIP_SHA256:
            raise RuntimeError("Checksum mismatch for the downloaded archive; delete it and retry.")
        with zipfile.ZipFile(archive) as z:
            z.extract(XLSX, root)
        archive.unlink()
    if sha256(xlsx) != XLSX_SHA256:
        raise RuntimeError(f"Checksum mismatch for {xlsx}; delete it and download again.")
    return xlsx
