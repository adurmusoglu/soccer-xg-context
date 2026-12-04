"""Acquire the pinned StatsBomb Open Data cohort without cloning the repository."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep
from urllib.error import URLError
from urllib.request import Request, urlopen

REPOSITORY = "https://github.com/hudl/open-data"
COMMIT = "4b73468fc5b0f1950f9f66fada70ad3a4f9327cb"
RAW_URL = f"https://raw.githubusercontent.com/hudl/open-data/{COMMIT}/data"
TREE_URL = f"https://api.github.com/repos/hudl/open-data/git/trees/{COMMIT}?recursive=1"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "statsbomb"
# Premier League, La Liga and Serie A, all in 2015/16.
SELECTION = ((2, 27), (11, 27), (12, 27))


def fetch(url):
    """Retry transient network errors with a short backoff."""
    request = Request(url, headers={"User-Agent": "soccer-xg-context"})
    for delay in (1, 2, 4, None):
        try:
            with urlopen(request, timeout=60) as response:
                return response.read()
        except (URLError, OSError) as error:
            if delay is None or getattr(error, "code", 500) in {400, 401, 404}:
                raise RuntimeError(f"Could not download {url}: {error}") from error
            sleep(delay)


def blob_hash(content):
    """Compute the Git blob ID from the bytes as stored in the repository."""
    digest = hashlib.sha1(f"blob {len(content)}\0".encode(), usedforsecurity=False)
    digest.update(content)
    return digest.hexdigest()


def write_atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            temporary.write(content)
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def acquire(raw_dir, relative_path, expected_hash):
    """Keep a byte-identical copy and return whether it was downloaded."""
    path = raw_dir / relative_path
    if path.is_file() and blob_hash(path.read_bytes()) == expected_hash:
        return False

    content = fetch(f"{RAW_URL}/{relative_path}")
    if blob_hash(content) != expected_hash:
        raise ValueError(f"Git blob verification failed for {relative_path}")
    write_atomic(path, content)
    return True


def download(raw_dir=RAW_DIR, workers=12):
    tree = json.loads(fetch(TREE_URL))
    if tree["truncated"]:
        raise ValueError("GitHub returned an incomplete verification tree")
    hashes = {
        entry["path"].removeprefix("data/"): entry["sha"]
        for entry in tree["tree"]
        if entry["type"] == "blob" and entry["path"].startswith("data/")
    }

    def save(relative_path):
        return acquire(raw_dir, relative_path, hashes[relative_path])

    downloaded = int(save("competitions.json"))
    catalog = {
        (row["competition_id"], row["season_id"]): row
        for row in json.loads((raw_dir / "competitions.json").read_bytes())
    }
    seasons = []
    match_ids = set()
    for competition_id, season_id in SELECTION:
        source = catalog[competition_id, season_id]
        path = f"matches/{competition_id}/{season_id}.json"
        downloaded += save(path)
        matches = json.loads((raw_dir / path).read_bytes())
        ids = sorted(match["match_id"] for match in matches)
        fixtures = {
            (match["home_team"]["home_team_id"], match["away_team"]["away_team_id"])
            for match in matches
        }
        teams = {team for fixture in fixtures for team in fixture}
        expected_fixtures = {(home, away) for home in teams for away in teams if home != away}
        if (
            len(teams) != 20 or fixtures != expected_fixtures or len(ids) != 380
            or len(set(ids)) != len(ids) or match_ids.intersection(ids)
            or any(
                match["competition"]["competition_id"] != competition_id
                or match["season"]["season_id"] != season_id
                or match["match_status"] != "available"
                for match in matches
            )
        ):
            raise ValueError(f"Incomplete or inconsistent fixture list in {path}")
        match_ids.update(ids)
        seasons.append({
            "competition_id": competition_id,
            "competition_name": source["competition_name"],
            "season_id": season_id,
            "season_name": source["season_name"],
            "match_ids": ids,
        })

    print(f"Verifying or downloading {len(match_ids):,} event files", flush=True)
    event_paths = [f"events/{match_id}.json" for match_id in sorted(match_ids)]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for checked, was_downloaded in enumerate(pool.map(save, event_paths), start=1):
            downloaded += was_downloaded
            if checked % 100 == 0:
                print(f"Verified {checked:,}/{len(event_paths):,} event files", flush=True)

    manifest_path = raw_dir / "source_manifest.json"
    manifest = {
        "repository": REPOSITORY,
        "commit": COMMIT,
        "download_date": date.today().isoformat(),
        "selections": seasons,
    }
    if manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_bytes())
        except (ValueError, UnicodeError):
            previous = None
        if isinstance(previous, dict) and all(
            previous.get(key) == manifest[key] for key in ("repository", "commit", "selections")
        ) and isinstance(previous.get("download_date"), str):
            manifest["download_date"] = previous["download_date"]
    manifest_content = (json.dumps(manifest, indent=2) + "\n").encode()
    if not manifest_path.is_file() or manifest_path.read_bytes() != manifest_content:
        write_atomic(manifest_path, manifest_content)

    total = len(event_paths) + len(seasons) + 1
    print(f"{downloaded:,} downloaded, {total - downloaded:,} already valid")
    print(f"Source manifest at {manifest_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    download(args.raw_dir, args.workers)
