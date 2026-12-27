#!/usr/bin/env python3
"""Download only color_signals and ground_truth from public OSF rPPG dataset."""
import concurrent.futures
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

DEST = Path("data/OSF-rPPG")
ROOTS = {
    "color_signals": "5b12869d64f25a0019745f60",
    "ground_truth": "5b12849564f25a000e75b218",
}


def get_json(url):
    req = urllib.request.Request(url, headers={"User-Agent": "rppg-pos-monitor"})
    with urllib.request.urlopen(req, timeout=40) as response:
        return json.load(response)


def related_href(data, name):
    rel = data.get("relationships", {}).get(name, {})
    return (rel.get("links", {}).get("related") or {}).get("href")


def list_related(url):
    items = []
    while url:
        data = get_json(url)
        items.extend(data.get("data", []))
        url = data.get("links", {}).get("next")
    return items


def children_items(folder_data):
    for rel_name in ("children", "files"):
        href = related_href(folder_data, rel_name)
        if href:
            return list_related(href)
    return []


def walk_folder(folder_id, relative_prefix):
    data = get_json(f"https://api.osf.io/v2/files/{folder_id}/")["data"]
    found = []
    for item in children_items(data):
        attrs = item["attributes"]
        name = attrs["name"]
        relative = relative_prefix / name
        if attrs.get("kind") == "folder":
            found.extend(walk_folder(item["id"], relative))
        else:
            download = item.get("links", {}).get("download")
            if download:
                found.append({"relative": str(relative), "size": attrs.get("size") or 0, "download": download, "guid": item.get("id")})
    return found


def download_one(entry):
    target = DEST / entry["relative"]
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = entry["size"]
    if target.exists() and expected and target.stat().st_size == expected:
        data = target.read_bytes()
        return {**entry, "path": str(target), "sha256": hashlib.sha256(data).hexdigest(), "skipped": True}
    req = urllib.request.Request(entry["download"], headers={"User-Agent": "rppg-pos-monitor"})
    with urllib.request.urlopen(req, timeout=90) as response, target.open("wb") as out:
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    if expected and target.stat().st_size != expected:
        raise IOError(f"Size mismatch for {target}: {target.stat().st_size} != {expected}")
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    return {**entry, "path": str(target), "sha256": digest, "skipped": False}


def main():
    global DEST
    import argparse
    ap = argparse.ArgumentParser(description="Download color_signals and ground_truth from public OSF-rPPG")
    ap.add_argument("--dest", default=str(DEST), help="Destination data directory (default: data/OSF-rPPG)")
    args = ap.parse_args()
    DEST = Path(args.dest)
    DEST.mkdir(parents=True, exist_ok=True)
    all_entries = []
    for name, folder_id in ROOTS.items():
        entries = walk_folder(folder_id, Path(name))
        all_entries.extend(entries)
        total = sum(e["size"] for e in entries)
        print(f"{name}: files={len(entries)}, bytes={total}", flush=True)
    total = sum(e["size"] for e in all_entries)
    print(f"TOTAL files={len(all_entries)}, bytes={total}", flush=True)
    if total > 500 * 1024 * 1024:
        raise RuntimeError("Expected lightweight text data but found >500 MB; stopping before download")

    results = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(download_one, e) for e in all_entries]
        for idx, future in enumerate(futures, 1):
            results.append(future.result())
            if idx % 20 == 0 or idx == len(futures):
                print(f"DOWNLOADED {idx}/{len(futures)}", flush=True)
    manifest = {
        "source": "https://osf.io/fdrbh/",
        "scope": "color_signals and ground_truth only; pipeline_rmse intentionally excluded",
        "total_declared_bytes": total,
        "files": results,
    }
    (DEST / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"MANIFEST {DEST / 'download_manifest.json'}")


if __name__ == "__main__":
    main()
