"""Build class-level timbre score table from train split."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def find_project_root() -> Path:
    current = Path(__file__).resolve().parent.parent
    if (current / "pyproject.toml").is_file():
        return current
    raise FileNotFoundError("Project root not found.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build piano timbre score table.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--subset", type=str, default="8_class")
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--output-dir", type=str, default="outputs/tables")
    args = parser.parse_args()

    if args.split == "test":
        print("ERROR: Refusing to build score table from test split.", file=sys.stderr)
        return 1

    project_root = find_project_root()
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from piano_timbre_hapa.data.metadata import HF_DATASET_NAME
    from piano_timbre_hapa.scoring.score_table import build_score_table, validate_score_table
    from piano_timbre_hapa.utils.config import load_config
    from piano_timbre_hapa.utils.logger import get_logger
    from piano_timbre_hapa.utils.paths import apply_env_path_overrides, load_dotenv_file, resolve_path

    logger = get_logger("build_score_table")
    load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    config = load_config(project_root / args.config)
    data_cfg = config.get("data", {})
    dataset_name = data_cfg.get("dataset_name", HF_DATASET_NAME)
    cache_dir = resolve_path(project_root, data_cfg.get("cache_dir", "data/raw/hf_datasets_cache"))
    output_dir = resolve_path(project_root, args.output_dir)

    logger.info("dataset_name=%s subset=%s split=%s", dataset_name, args.subset, args.split)

    table = build_score_table(
        dataset_name=dataset_name,
        subset=args.subset,
        split=args.split,
        output_dir=output_dir,
        cache_dir=cache_dir,
    )
    validate_score_table(table)

    from piano_timbre_hapa.data.download import load_dataset_split

    ds = load_dataset_split(dataset_name, args.subset, args.split, cache_dir)
    labels = ds["label"]
    counts: dict[int, int] = {}
    for label in labels:
        class_id = int(label)
        counts[class_id] = counts.get(class_id, 0) + 1

    for class_id in sorted(table.keys()):
        entry = table[class_id]
        logger.info(
            "class %d (%s) n=%d: bass=%.3f mid=%.3f treble=%.3f avg=%.3f",
            class_id,
            entry["class_name"],
            counts.get(class_id, 0),
            entry["bass_score"],
            entry["mid_score"],
            entry["treble_score"],
            entry["avg_score"],
        )

    logger.info("Wrote %s", output_dir / "piano_score_table.csv")
    logger.info("Wrote %s", output_dir / "piano_score_table.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
