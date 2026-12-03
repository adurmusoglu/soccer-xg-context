"""Build the eligible shot table, pre-contact features and the chronological test split.

Run from the repository root after scripts/download_data.py:

    python scripts/build_dataset.py

Writes to data/processed/ (gitignored, because StatsBomb restricts redistribution):
    development.csv      eligible shots from matches before TEST_START
    test.csv             eligible shots from matches on/after TEST_START (do not explore)
    splits.csv           one row per match: date, competition and partition
    eligibility_log.csv  rows removed by each eligibility rule

Coordinates follow StatsBomb's 120 x 80 pitch (units roughly yards), with the
shooting team always attacking toward x = 120.
"""

import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.load_data import RAW_DIR, load_matches, load_shots  # noqa: E402

OUT_DIR = ROOT / "data" / "processed"
TEST_START = pd.Timestamp("2016-04-01")
GOAL_CENTER = np.array([120.0, 40.0])
LEFT_POST = np.array([120.0, 36.0])
RIGHT_POST = np.array([120.0, 44.0])
GOALKEEPER_POSITION_ID = 1

SPATIAL_FEATURES = ["distance", "angle"]
CONTEXT_FEATURES = [
    "body_part", "technique", "shot_type", "play_pattern",
    "under_pressure", "first_time", "one_on_one", "open_goal",
    "assist_type", "pass_height",
    "defenders_in_cone", "gk_in_cone", "gk_distance",
]
ID_COLUMNS = [
    "match_id", "shot_id", "match_date", "competition_id", "team_id", "player_id",
    "period", "minute", "second", "index", "x", "y",
]
ANALYSIS_ONLY = ["outcome", "sb_xg"]  # never predictors: outcome and provider model output


# ---------------------------------------------------------------- geometry

def shot_geometry(x, y):
    """Distance to goal center and angle (degrees) subtended by the posts.

    The angle is between the vectors from the shot to each post, computed as
    atan2(|cross|, dot) so it is stable for every location on the pitch.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    distance = np.hypot(GOAL_CENTER[0] - x, GOAL_CENTER[1] - y)
    ax, ay = LEFT_POST[0] - x, LEFT_POST[1] - y
    bx, by = RIGHT_POST[0] - x, RIGHT_POST[1] - y
    angle = np.degrees(np.arctan2(np.abs(ax * by - ay * bx), ax * bx + ay * by))
    return distance, angle


def in_shot_cone(point, shot):
    """Whether a player location lies inside the triangle shot -> left post -> right post."""
    p = np.asarray(point, dtype=float)
    vertices = [np.asarray(shot, dtype=float), LEFT_POST, RIGHT_POST]
    signs = []
    for a, b in zip(vertices, vertices[1:] + vertices[:1]):
        signs.append((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))
    return not (min(signs) < 0 < max(signs))


def check_geometry():
    """Hand-checkable cases; the script refuses to run if any fails."""
    d, a = shot_geometry([108.0], [40.0])  # 12 units straight out
    assert np.isclose(d[0], 12.0) and np.isclose(a[0], np.degrees(2 * np.arctan(4 / 12)))
    d, a = shot_geometry([120.0], [20.0])  # on the goal line, wide of the posts
    assert np.isclose(d[0], 20.0) and np.isclose(a[0], 0.0)
    d, a = shot_geometry([114.0], [30.0])  # off-center: vectors (6, 6) and (6, 14)
    assert np.isclose(d[0], np.hypot(6, 10))
    assert np.isclose(a[0], np.degrees(np.arctan2(14 / 6, 1) - np.arctan2(1, 1)))
    assert in_shot_cone([114, 40], [108, 40]) and not in_shot_cone([100, 40], [108, 40])
    assert not in_shot_cone([115, 50], [108, 40])


# ---------------------------------------------------------------- eligibility

def apply_eligibility(shots):
    """Apply each rule in order and return (eligible shots, log of removals)."""
    has_xy = shots[["x", "y"]].notna().all(axis=1)
    on_pitch = has_xy & shots["x"].between(0, 120) & shots["y"].between(0, 80)
    rules = [
        ("shootout", "Penalty shootout (period 5)", shots["period"].eq(5)),
        ("penalty", "In-play penalty", shots["shot.type.name"].eq("Penalty")),
        ("unknown_outcome", "Outcome not mapped to goal / no goal", shots["goal"].isna()),
        ("invalid_location", "Missing or off-pitch start location", ~on_pitch),
    ]
    log = [{"step": "start", "rule": "All recorded Shot events", "removed": 0,
            "remaining": len(shots)}]
    keep = pd.Series(True, index=shots.index)
    for step, rule, drop in rules:
        removed = (keep & drop).sum()
        keep &= ~drop
        log.append({"step": step, "rule": rule, "removed": int(removed),
                    "remaining": int(keep.sum())})
    return shots.loc[keep].copy(), pd.DataFrame(log)


# ---------------------------------------------------------------- features

def flag(series):
    """StatsBomb boolean qualifiers are recorded only when true; absence means false."""
    return series.eq(True).astype("int8")


def assist_type(shots):
    linked = shots["assist.index"].notna()
    through = (shots["assist.pass.technique.name"].eq("Through Ball")
               | shots["assist.pass.through_ball"].eq(True))
    return pd.Series(np.select(
        [~linked, shots["assist.pass.cut_back"].eq(True), shots["assist.pass.cross"].eq(True),
         through],
        ["none", "cutback", "cross", "through_ball"],
        default="other_pass",
    ), index=shots.index)


def freeze_frame_features(frame, shot_xy):
    """Opponent positions at shot contact. NaN when no frame or no keeper is recorded."""
    result = {"defenders_in_cone": np.nan, "gk_in_cone": np.nan, "gk_distance": np.nan}
    if not isinstance(frame, list) or not frame:
        return result
    opponents = [p for p in frame if p.get("teammate") is False and p.get("location")]
    keepers = [p for p in opponents if p["position"]["id"] == GOALKEEPER_POSITION_ID]
    outfield = [p for p in opponents if p["position"]["id"] != GOALKEEPER_POSITION_ID]
    result["defenders_in_cone"] = sum(in_shot_cone(p["location"], shot_xy) for p in outfield)
    if keepers:
        keeper = keepers[0]["location"]
        result["gk_in_cone"] = int(in_shot_cone(keeper, shot_xy))
        result["gk_distance"] = float(np.hypot(*(GOAL_CENTER - np.asarray(keeper, float))))
    return result


def build_features(shots):
    out = pd.DataFrame(index=shots.index)
    out["match_id"] = shots["match_id"]
    out["shot_id"] = shots["id"]
    out["match_date"] = shots["match_date"].dt.strftime("%Y-%m-%d")
    out["competition_id"] = shots["competition_id"]
    out["team_id"] = shots["team.id"]
    out["player_id"] = shots["player.id"]
    for column in ["period", "minute", "second", "index", "x", "y"]:
        out[column] = shots[column]

    out["distance"], out["angle"] = shot_geometry(shots["x"], shots["y"])

    body = shots["shot.body_part.name"]
    out["body_part"] = np.select(
        [body.isin(["Right Foot", "Left Foot"]), body.eq("Head")], ["foot", "head"], "other")
    # A lob is defined by the ball's flight after contact, so it is not known at the
    # prediction moment; fold it into Normal rather than drop the shots.
    out["technique"] = shots["shot.technique.name"].replace({"Lob": "Normal"})
    out["shot_type"] = shots["shot.type.name"]
    out["play_pattern"] = shots["play_pattern.name"]
    out["under_pressure"] = flag(shots["under_pressure"])
    out["first_time"] = flag(shots["shot.first_time"])
    out["one_on_one"] = flag(shots["shot.one_on_one"])
    out["open_goal"] = flag(shots["shot.open_goal"])
    out["assist_type"] = assist_type(shots)
    out["pass_height"] = (shots["assist.pass.height.name"]
                          .str.replace(" Pass", "", regex=False).str.lower().fillna("none"))

    frames = [freeze_frame_features(frame, (x, y)) for frame, x, y
              in zip(shots["shot.freeze_frame"], shots["x"], shots["y"])]
    out[["defenders_in_cone", "gk_in_cone", "gk_distance"]] = pd.DataFrame(
        frames, index=shots.index)

    out["outcome"] = shots["shot.outcome.name"]
    out["sb_xg"] = shots["shot.statsbomb_xg"]
    out["goal"] = shots["goal"].astype("int8")
    return out[ID_COLUMNS + SPATIAL_FEATURES + CONTEXT_FEATURES + ANALYSIS_ONLY + ["goal"]]


# ---------------------------------------------------------------- split

def make_splits(matches):
    splits = pd.DataFrame({
        "match_id": matches["match_id"],
        "match_date": matches["match_date"].dt.strftime("%Y-%m-%d"),
        "competition_id": matches["competition_id"],
        "competition": matches["competition.competition_name"],
        "partition": np.where(matches["match_date"] >= TEST_START, "test", "development"),
    })
    assert splits["match_id"].is_unique
    return splits


def build(raw_dir=RAW_DIR, out_dir=OUT_DIR):
    check_geometry()
    matches = load_matches(raw_dir)
    print(f"Loading shots from {len(matches):,} matches ...", flush=True)
    raw_shots = load_shots(matches, raw_dir)
    eligible, log = apply_eligibility(raw_shots)
    data = build_features(eligible).reset_index(drop=True)
    splits = make_splits(matches)

    # Integrity checks on keys, split boundary and spatial features.
    assert not data.duplicated(["match_id", "shot_id"]).any(), "duplicate shot keys"
    assert data["match_id"].isin(splits["match_id"]).all(), "shot from unknown match"
    assert data[SPATIAL_FEATURES].notna().all().all(), "missing spatial feature"
    assert data["goal"].isin([0, 1]).all()
    data = data.merge(splits[["match_id", "partition"]], on="match_id", validate="many_to_one")
    dev = data[data["partition"].eq("development")].drop(columns="partition")
    test = data[data["partition"].eq("test")].drop(columns="partition")
    assert not set(dev["match_id"]) & set(test["match_id"]), "match in both partitions"
    assert pd.to_datetime(dev["match_date"]).max() < TEST_START <= pd.to_datetime(test["match_date"]).min()

    out_dir.mkdir(parents=True, exist_ok=True)
    dev.to_csv(out_dir / "development.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    splits.to_csv(out_dir / "splits.csv", index=False)
    log.to_csv(out_dir / "eligibility_log.csv", index=False)

    print(log.to_string(index=False))
    print(splits.groupby("partition").agg(
        matches=("match_id", "size"), first=("match_date", "min"), last=("match_date", "max")
    ).to_string())
    print(f"Development: {len(dev):,} shots, {int(dev['goal'].sum()):,} goals")
    print(f"Test: {len(test):,} shots (outcomes not summarized; reserved for final evaluation)")
    print(f"Wrote {out_dir}")
    return dev, test, splits, log


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = parser.parse_args()
    build(args.raw_dir, args.out_dir)
