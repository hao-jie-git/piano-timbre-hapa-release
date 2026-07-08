"""Download ccmusic-database/pianos from Hugging Face."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def find_project_root() -> Path:
    current = Path(__file__).resolve().parent.parent
    if (current / "pyproject.toml").is_file():
        return current
    for candidate in current.parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("Project root not found.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Download Hugging Face piano dataset.")
    parser.add_argument("--config", type=str, default="configs/data.yaml")
    parser.add_argument("--configs", nargs="+", default=None)
    parser.add_argument("--splits", nargs="+", default=None)
    parser.add_argument("--max-preview", type=int, default=0)
    args = parser.parse_args()

    project_root = find_project_root()
    src_dir = project_root / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))

    from piano_timbre_hapa.data.download import (
        download_requested_splits,
        load_dataset_split,
        save_download_summary,
    )
    from piano_timbre_hapa.utils.config import load_config
    from piano_timbre_hapa.utils.logger import get_logger
    from piano_timbre_hapa.utils.paths import apply_env_path_overrides, load_dotenv_file, resolve_path

    logger = get_logger("download_dataset")
    load_dotenv_file(project_root)
    apply_env_path_overrides(project_root)

    config_path = project_root / args.config
    config = load_config(config_path)
    dataset_cfg = config["dataset"]

    hf_name = dataset_cfg["hf_name"]
    config_names = args.configs or dataset_cfg["configs"]
    splits = args.splits or dataset_cfg["splits"]
    cache_dir = resolve_path(project_root, dataset_cfg["cache_dir"])

    cache_dir.mkdir(parents=True, exist_ok=True)
    logger.info("HF dataset: %s", hf_name)
    logger.info("Cache dir: %s", cache_dir)

    if args.max_preview > 0:
        config_name = config_names[0]
        split = splits[0]
        ds = load_dataset_split(hf_name, config_name, split, cache_dir)
        logger.info("Preview %s/%s rows=%s features=%s", config_name, split, len(ds), list(ds.features))
        for index in range(min(args.max_preview, len(ds))):
            sample = ds[index]
            logger.info("Sample %s keys: %s", index, list(sample.keys()))
        return 0

    try:
        summary = download_requested_splits(hf_name, config_names, splits, cache_dir)
    except Exception as exc:
        logger.error("Download failed: %s", exc)
        logger.error("Possible causes: network, HF access, token required, bad config/split name.")
        return 1

    csv_path = resolve_path(project_root, dataset_cfg["output_summary_csv"])
    json_path = resolve_path(project_root, dataset_cfg["output_summary_json"])
    save_download_summary(summary, csv_path, json_path)

    expected = {
        ("8_class", "train"): 531,
        ("8_class", "validation"): 68,
        ("8_class", "test"): 69,
        ("eval", "train"): 14678,
        ("eval", "validation"): 1835,
        ("eval", "test"): 1839,
    }
    for item in summary:
        key = (item["config_name"], item["split"])
        if key in expected and item["num_rows"] != expected[key]:
            logger.warning(
                "Row count mismatch for %s/%s: expected %s got %s",
                key[0],
                key[1],
                expected[key],
                item["num_rows"],
            )

    for item in summary:
        logger.info(
            "%s/%s rows=%s features=%s",
            item["config_name"],
            item["split"],
            item["num_rows"],
            item["features"],
        )

    logger.info("Summary saved: %s", csv_path)
    logger.info("Summary saved: %s", json_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
