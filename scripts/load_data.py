"""Load the acquired StatsBomb matches, full event streams and shot rows."""

import argparse
import json
from pathlib import Path

import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "statsbomb"
MATCH_COLUMNS = ["match_id", "match_date", "kick_off", "competition_id", "season_id"]
SHOT_COLUMNS = [
    *MATCH_COLUMNS, "id", "index", "period", "timestamp", "minute", "second",
    "team.id", "player.id", "possession", "play_pattern.name", "location",
    "under_pressure", "off_camera", "shot.body_part.name", "shot.technique.name",
    "shot.type.name", "shot.outcome.id", "shot.outcome.name", "shot.key_pass_id",
    "shot.freeze_frame", "shot.first_time", "shot.one_on_one", "shot.open_goal",
    "shot.statsbomb_xg",
]
PASS_COLUMNS = [
    "index", "period", "timestamp", "location", "pass.end_location", "pass.type.name",
    "pass.height.name", "pass.technique.name", "pass.cross", "pass.cut_back",
    "pass.through_ball", "pass.assisted_shot_id",
]
GOAL_BY_OUTCOME = {
    96: 0,   # Blocked
    97: 1,   # Goal
    98: 0,   # Off T
    99: 0,   # Post
    100: 0,  # Saved
    101: 0,  # Wayward
    115: 0,  # Saved Off T
    116: 0,  # Saved to Post
}


def load_matches(raw_dir=RAW_DIR):
    """Return one row per manifest match, ordered by match date and kickoff."""
    manifest_path = raw_dir / "source_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{manifest_path} is missing. Run scripts/download_data.py first.")
    manifest = json.loads(manifest_path.read_bytes())
    records = []
    for selection in manifest["selections"]:
        competition_id = selection["competition_id"]
        season_id = selection["season_id"]
        path = raw_dir / "matches" / str(competition_id) / f"{season_id}.json"
        matches = json.loads(path.read_bytes())
        if sorted(match["match_id"] for match in matches) != selection["match_ids"]:
            raise ValueError(f"{path} does not match the source manifest")
        records.extend(matches)

    matches = pd.json_normalize(records).rename(columns={
        "competition.competition_id": "competition_id",
        "season.season_id": "season_id",
    })
    if matches["match_id"].isna().any() or matches["match_id"].duplicated().any():
        raise ValueError("Match metadata requires unique, non-missing match IDs")
    matches["match_date"] = pd.to_datetime(matches["match_date"], format="%Y-%m-%d")
    return matches.sort_values(["match_date", "kick_off", "match_id"], ignore_index=True)


def iter_match_events(matches=None, raw_dir=RAW_DIR):
    """Yield (match ID, full event DataFrame) in match-date and provider event order.

    Pass a subset of load_matches() to read only those games. Match metadata is
    available in the matches table, with common join columns repeated on events.
    """
    if matches is None:
        matches = load_matches(raw_dir)
    for match in matches[MATCH_COLUMNS].itertuples(index=False):
        path = raw_dir / "events" / f"{match.match_id}.json"
        events = pd.json_normalize(json.loads(path.read_bytes()))
        if events.empty:
            raise ValueError(f"No events in {path}")
        order = events["index"]
        ids = events["id"]
        if (
            ids.isna().any() or ids.duplicated().any()
            or order.isna().any() or order.duplicated().any()
            or not order.is_monotonic_increasing
        ):
            raise ValueError(f"Missing, duplicate or out-of-order event keys in {path}")
        yield match.match_id, events.assign(**match._asdict())


def shot_rows(events):
    """Extract raw Shot rows from one match and attach explicitly linked earlier passes."""
    shots = events.loc[events["type.name"].eq("Shot")].reindex(columns=SHOT_COLUMNS)
    shots["goal"] = shots["shot.outcome.id"].map(GOAL_BY_OUTCOME).astype("Int8")
    coordinates = shots["location"].map(
        lambda value: value if isinstance(value, list) and len(value) == 2 else [None, None]
    )
    xy = pd.DataFrame(coordinates.tolist(), index=shots.index, columns=["x", "y"])
    shots[["x", "y"]] = xy

    passes = events.loc[events["type.name"].eq("Pass")].set_index(["match_id", "id"])
    passes = passes.reindex(columns=PASS_COLUMNS).add_prefix("assist.")
    shots = shots.join(passes, on=["match_id", "shot.key_pass_id"], validate="many_to_one")
    linked_earlier = shots["assist.index"].lt(shots["index"])
    shots.loc[~linked_earlier, passes.columns] = pd.NA
    return shots


def load_shots(matches=None, raw_dir=RAW_DIR):
    """Return one row per recorded Shot, retaining penalties and nullable labels."""
    batches = [shot_rows(events) for _, events in iter_match_events(matches, raw_dir)]
    if not batches:
        return pd.DataFrame(columns=[*SHOT_COLUMNS, "goal", "x", "y", *(
            f"assist.{name}" for name in PASS_COLUMNS
        )])
    return pd.concat(batches, ignore_index=True)


def inspect(matches, raw_dir):
    """Print mechanical coverage counts without goal rates or feature comparisons."""
    totals = {}
    outcomes = set()
    for _, events in iter_match_events(matches, raw_dir):
        shots = shot_rows(events)
        frames = shots["shot.freeze_frame"].dropna()
        nonempty_frames = frames[frames.map(len).gt(0)]
        opponents = nonempty_frames.map(
            lambda frame: [player for player in frame if player["teammate"] is False]
        )
        summary = pd.Series({
            "matches": 1,
            "events": len(events),
            "shots": len(shots),
            "known_outcome": shots["goal"].count(),
            "location": shots[["x", "y"]].notna().all(axis=1).sum(),
            "location_outside_pitch": (
                shots[["x", "y"]].notna().all(axis=1)
                & ~(shots["x"].between(0, 120) & shots["y"].between(0, 80))
            ).sum(),
            "body_part": shots["shot.body_part.name"].count(),
            "technique": shots["shot.technique.name"].count(),
            "shot_type": shots["shot.type.name"].count(),
            "pressure_flag_true": shots["under_pressure"].eq(True).sum(),
            "off_camera_shot": shots["off_camera"].eq(True).sum(),
            "freeze_frame": len(nonempty_frames),
            "frame_with_opponent": opponents.map(bool).sum(),
            "frame_with_opposing_keeper": opponents.map(
                lambda frame: any(player["position"]["id"] == 1 for player in frame)
            ).sum(),
            "key_pass_id": shots["shot.key_pass_id"].count(),
            "linked_earlier_pass": shots["assist.index"].count(),
            "reciprocal_pass_link": shots["assist.pass.assisted_shot_id"].eq(shots["id"]).sum(),
            "second_half_start": (events["type.name"].eq("Half Start") & events["period"].eq(2)).sum(),
            "second_half_end": (events["type.name"].eq("Half End") & events["period"].eq(2)).sum(),
            "early_video_end": events.get("half_end.early_video_end", pd.Series(dtype=bool)).eq(True).sum(),
            "late_video_start": events.get("half_start.late_video_start", pd.Series(dtype=bool)).eq(True).sum(),
        }, dtype="int64")
        competition = events["competition_id"].iat[0]
        totals[competition] = totals.get(competition, 0) + summary
        outcomes.update(shots["shot.outcome.name"].dropna().unique())
    coverage = pd.DataFrame(totals).rename(columns={
        2: "Premier League", 11: "La Liga", 12: "Serie A",
    })
    coverage["Total"] = coverage.sum(axis=1)
    print(coverage.to_string())
    print("Recorded shot outcome categories:", ", ".join(sorted(outcomes)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--match-id", type=int, nargs="+", help="Inspect selected match IDs only")
    args = parser.parse_args()
    matches = load_matches(args.raw_dir)
    if args.match_id is not None:
        unknown = set(args.match_id).difference(matches["match_id"])
        if unknown:
            parser.error(f"Match IDs outside the manifest: {sorted(unknown)}")
        matches = matches[matches["match_id"].isin(args.match_id)]
    inspect(matches, args.raw_dir)
