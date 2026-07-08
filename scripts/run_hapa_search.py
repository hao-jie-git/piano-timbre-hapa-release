"""Three-stage HAPA hyperparameter search: 3a coarse (40) / 3b fine (20) / 3c best refit.

Design & justification: HAPA_SEARCH_PLAN.md. Grid spec: configs/hapa_search.yaml.

Selection uses validation macro-F1 ONLY; the test split is never touched here. Each
trial reuses the validated scripts/train_hapa_full.py training loop via subprocess.
All per-trial curves/metrics/configs are archived under reports/final/hapa_search/ so
they survive top-k weight pruning (paper analyst needs them).
"""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def find_project_root() -> Path:
    current = Path(__file__).resolve().parent.parent
    if (current / "pyproject.toml").is_file():
        return current
    raise FileNotFoundError("Project root not found.")


ROOT = find_project_root()

PARAM_KEYS = [
    "harmonic_mode",
    "harmonic_mask_strength",
    "num_harmonics",
    "lambda_adv",
    "warmup",
    "grl_lambda",
    "learning_rate",
    "weight_decay",
    "batch_size",
    "gamma",
    "epochs",
    "early_stopping_patience",
]

RESULT_KEYS = [
    "status",
    "best_epoch",
    "epochs_ran",
    "val_acc",
    "val_macro_f1",
    "val_top3_acc",
    "val_zone_acc",
    "train_time_sec",
    "timestamp",
    "config_path",
    "train_log_path",
    "weight_dir",
    "weight_kept",
    "note",
]

MASTER_COLUMNS = ["stage", "trial_id", *PARAM_KEYS, *RESULT_KEYS]


def _now() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_yaml(path: Path) -> dict[str, Any]:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


# --------------------------------------------------------------------------- #
# Trial parameter assembly
# --------------------------------------------------------------------------- #
def base_params(cfg: dict[str, Any]) -> dict[str, Any]:
    b = cfg["base"]
    return {
        "backbone_name": str(b.get("backbone_name", "resnet18")),
        "pretrained": bool(b.get("pretrained", True)),
        "embedding_dim": int(b.get("embedding_dim", 512)),
        "input_mode": str(b.get("input_mode", "mel_harmonic")),
        "use_zone_adversary": bool(b.get("use_zone_adversary", True)),
        "piano_loss": str(b.get("piano_loss", "focal")),
        "harmonic_mode": str(b.get("harmonic_mode", "soft_attention")),
        "harmonic_mask_strength": float(b.get("harmonic_mask_strength", 0.5)),
        "num_harmonics": int(b.get("num_harmonics", 8)),
        "lambda_adv": float(b.get("lambda_adv", 0.01)),
        "warmup": str(b.get("warmup", "none")),
        "grl_lambda": float(b.get("grl_lambda", 1.0)),
        "learning_rate": float(b.get("learning_rate", 1e-4)),
        "weight_decay": float(b.get("weight_decay", 1e-4)),
        "batch_size": int(b.get("batch_size", 16)),
        "gamma": float(b.get("gamma", 2.0)),
        "epochs": int(b.get("epochs", 30)),
        "early_stopping_patience": int(b.get("early_stopping_patience", 8)),
    }


def expand_stage_a(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    base = base_params(cfg)
    sa = cfg["stage_a"]
    core = sa["core_factorial"]
    trials: list[dict[str, Any]] = []
    idx = 0
    for mode, lam, nh in itertools.product(
        core["harmonic_mode"], core["lambda_adv"], core["num_harmonics"]
    ):
        idx += 1
        p = dict(base)
        p.update(harmonic_mode=str(mode), lambda_adv=float(lam), num_harmonics=int(nh))
        p["stage"] = "a"
        p["trial_id"] = f"hapa_a_{idx:04d}"
        p["note"] = "core"
        trials.append(p)
    for override in sa.get("ofat", []):
        idx += 1
        p = dict(base)
        for k, v in override.items():
            p[k] = v
        p["stage"] = "a"
        p["trial_id"] = f"hapa_a_{idx:04d}"
        p["note"] = "ofat:" + ",".join(f"{k}={v}" for k, v in override.items())
        trials.append(p)
    return trials


def _pick(candidates: list[Any], exclude: Any, pool: list[Any], k: int) -> list[Any]:
    """Deduped candidates != exclude, padded from pool, truncated to k."""
    out: list[Any] = []
    for v in [*candidates, *pool]:
        if v == exclude or v in out:
            continue
        out.append(v)
        if len(out) >= k:
            break
    return out


def build_stage_b(cfg: dict[str, Any], best: dict[str, Any]) -> list[dict[str, Any]]:
    """One-factor-at-a-time refinement around the coarse best config C*."""
    sb = cfg["stage_b"]
    n = int(sb.get("n_trials", 20))
    cstar = {k: best[k] for k in PARAM_KEYS}
    mode = str(cstar["harmonic_mode"])
    overrides: list[tuple[str, Any, str]] = []

    lam = float(cstar["lambda_adv"])
    if lam > 0:
        lam_cand = [round(lam * float(m), 6) for m in sb["lambda_adv_multipliers"]]
    else:
        lam_cand = [0.0, 0.003, 0.006, 0.01, 0.02, 0.05]
    lam_vals = _pick(lam_cand, lam, [0.003, 0.006, 0.01, 0.02, 0.03, 0.05, 0.1], 6)
    overrides += [("lambda_adv", v, "lambda_fine") for v in lam_vals]

    if mode == "two_channel_input":
        nh_cand = [int(x) for x in sb.get("num_harmonics_fallback", [3, 6, 10, 16])]
        nh_vals = _pick(nh_cand, int(cstar["num_harmonics"]), [3, 6, 10, 16, 20], 4)
        overrides += [("num_harmonics", v, "num_harmonics_fine") for v in nh_vals]
    else:
        s = float(cstar["harmonic_mask_strength"])
        s_cand = [round(min(1.0, max(0.0, s + float(o))), 3) for o in sb["strength_offsets"]]
        s_vals = _pick(s_cand, s, [0.0, 0.1, 0.25, 0.5, 0.75, 1.0], 4)
        overrides += [("harmonic_mask_strength", v, "strength_fine") for v in s_vals]

    overrides += [("warmup", w, "warmup") for w in sb["warmup"] if w != cstar["warmup"]][:2]
    overrides += [
        ("learning_rate", float(v), "lr")
        for v in sb["learning_rate"]
        if float(v) != float(cstar["learning_rate"])
    ][:2]
    overrides += [
        ("weight_decay", float(v), "weight_decay")
        for v in sb["weight_decay"]
        if float(v) != float(cstar["weight_decay"])
    ][:2]
    overrides += [
        ("gamma", float(v), "gamma")
        for v in sb["gamma"]
        if float(v) != float(cstar["gamma"])
    ][:2]
    overrides += [
        ("grl_lambda", float(v), "grl_lambda")
        for v in sb["grl_lambda"]
        if float(v) != float(cstar["grl_lambda"])
    ][:2]

    pad_pool = [0.003, 0.006, 0.008, 0.015, 0.025, 0.04, 0.07, 0.09]
    j = 0
    while len(overrides) < n and j < len(pad_pool):
        v = pad_pool[j]
        j += 1
        if v != lam and all(not (f == "lambda_adv" and val == v) for f, val, _ in overrides):
            overrides.append(("lambda_adv", v, "lambda_pad"))
    overrides = overrides[:n]

    trials: list[dict[str, Any]] = []
    for i, (field, val, note) in enumerate(overrides, start=1):
        p = dict(cstar)
        p[field] = val
        # secondary structural keys not in PARAM_KEYS but needed by config writer:
        for extra in ("backbone_name", "pretrained", "embedding_dim", "input_mode",
                      "use_zone_adversary", "piano_loss"):
            p[extra] = best.get(extra, base_params(cfg)[extra])
        p["stage"] = "b"
        p["trial_id"] = f"hapa_b_{i:04d}"
        p["note"] = f"{note}:{field}={val}"
        trials.append(p)
    return trials


# --------------------------------------------------------------------------- #
# Config writing + training
# --------------------------------------------------------------------------- #
def write_trial_config(params: dict[str, Any], cfg: dict[str, Any], out_path: Path) -> Path:
    search = cfg["search"]
    base_cfg = load_yaml(ROOT / search.get("base_config", "configs/hapa_full.yaml"))
    base_cfg.setdefault("data", {})["dataset_config"] = str(search.get("dataset_config", "eval"))
    tr = base_cfg.setdefault("training", {})
    tr["device"] = str(search.get("device", "cuda"))
    tr["learning_rate"] = float(params["learning_rate"])
    tr["weight_decay"] = float(params["weight_decay"])
    tr["batch_size"] = int(params["batch_size"])
    tr["epochs"] = int(params["epochs"])
    tr["early_stopping_patience"] = int(params["early_stopping_patience"])
    md = base_cfg.setdefault("model", {})
    md["backbone_name"] = str(params.get("backbone_name", "resnet18"))
    md["pretrained"] = bool(params.get("pretrained", True))
    md["embedding_dim"] = int(params.get("embedding_dim", 512))
    md["grl_lambda"] = float(params["grl_lambda"])
    md["input_mode"] = str(params.get("input_mode", "mel_harmonic"))
    md["use_zone_adversary"] = bool(params.get("use_zone_adversary", True))
    ls = base_cfg.setdefault("loss", {})
    ls["piano_loss"] = str(params.get("piano_loss", "focal"))
    ls["name"] = str(params.get("piano_loss", "focal"))
    ls["gamma"] = float(params["gamma"])
    ls["lambda_zone"] = float(params["lambda_adv"])
    ls["lambda_adv"] = float(params["lambda_adv"])
    ls["lambda_warmup"] = str(params["warmup"])
    hi = base_cfg.setdefault("harmonic_input", {})
    hi["enabled"] = True
    hi["mode"] = str(params["harmonic_mode"])
    hi["strength"] = float(params["harmonic_mask_strength"])
    hi["max_harmonics"] = int(params["num_harmonics"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(base_cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out_path


def read_best_val_row(train_log: Path) -> dict[str, Any] | None:
    if not train_log.is_file():
        return None
    df = pd.read_csv(train_log)
    if df.empty or "val_macro_f1" not in df.columns:
        return None
    best = df.loc[df["val_macro_f1"].idxmax()]
    return {
        "best_epoch": int(best.get("epoch", 0)),
        "epochs_ran": int(len(df)),
        "val_acc": float(best.get("val_acc", float("nan"))),
        "val_macro_f1": float(best.get("val_macro_f1", float("nan"))),
        "val_top3_acc": float(best.get("val_top3_acc", float("nan"))),
        "val_zone_acc": float(best.get("val_zone_acc", float("nan"))),
    }


def run_trial(
    params: dict[str, Any],
    cfg: dict[str, Any],
    paths: dict[str, Path],
    dry_run: bool,
    max_epochs: int | None,
) -> dict[str, Any]:
    trial_id = params["trial_id"]
    stage = params["stage"]
    cfg_path = paths["configs"] / f"{trial_id}.yaml"
    out_dir = paths["ckpt_root"] / stage / trial_id
    write_trial_config(params, cfg, cfg_path)

    row = {"stage": stage, "trial_id": trial_id, **{k: params.get(k) for k in PARAM_KEYS}}
    row["config_path"] = _rel(cfg_path)
    row["note"] = params.get("note", "")
    if dry_run:
        row["status"] = "planned"
        row["weight_dir"] = _rel(out_dir)
        row["timestamp"] = _now()
        return row

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "scripts/train_hapa_full.py",
        "--config",
        _rel(cfg_path),
        "--experiment-name",
        trial_id,
        "--output-dir",
        _rel(out_dir),
    ]
    if max_epochs:
        cmd += ["--max-epochs", str(int(max_epochs))]
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(ROOT))
    dt = time.time() - t0

    train_log = out_dir / "train_log.csv"
    best = read_best_val_row(train_log)
    archive = paths["trials"] / trial_id
    archive.mkdir(parents=True, exist_ok=True)
    for name in ("train_log.csv", "val_metrics.json", "resolved_config.yaml", "training_curves.png"):
        src = out_dir / name
        if src.is_file():
            (archive / name).write_bytes(src.read_bytes())
    last = out_dir / "last_model.pth"
    if last.is_file():
        last.unlink()  # keep only best_model.pth per trial until stage-end pruning

    row["status"] = "completed" if (proc.returncode == 0 and best) else "failed"
    row["train_time_sec"] = round(dt, 1)
    row["timestamp"] = _now()
    row["train_log_path"] = _rel(archive / "train_log.csv")
    row["weight_dir"] = _rel(out_dir)
    row["weight_kept"] = (out_dir / "best_model.pth").is_file()
    if best:
        row.update(best)
    return row


# --------------------------------------------------------------------------- #
# Bookkeeping
# --------------------------------------------------------------------------- #
def load_master(path: Path) -> pd.DataFrame:
    if path.is_file():
        return pd.read_csv(path, keep_default_na=False)
    return pd.DataFrame(columns=MASTER_COLUMNS)


def upsert_master(df: pd.DataFrame, row: dict[str, Any], path: Path) -> pd.DataFrame:
    new = pd.DataFrame([row])
    if df.empty:
        df = new
    else:
        df = pd.concat([df[df["trial_id"] != row["trial_id"]], new], ignore_index=True)
    for col in MASTER_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[MASTER_COLUMNS]
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def write_leaderboard(df: pd.DataFrame, stage: str, path: Path) -> None:
    sub = df[(df["stage"] == stage) & (df["status"] == "completed")].copy()
    if sub.empty:
        return
    sub["val_macro_f1"] = pd.to_numeric(sub["val_macro_f1"], errors="coerce")
    sub = sub.sort_values("val_macro_f1", ascending=False)
    sub.to_csv(path, index=False)


def completed_best(df: pd.DataFrame, stages: list[str]) -> dict[str, Any] | None:
    sub = df[df["stage"].isin(stages) & (df["status"] == "completed")].copy()
    if sub.empty:
        return None
    sub["val_macro_f1"] = pd.to_numeric(sub["val_macro_f1"], errors="coerce")
    sub = sub.dropna(subset=["val_macro_f1"])
    if sub.empty:
        return None
    best = sub.loc[sub["val_macro_f1"].idxmax()]
    params = {k: best[k] for k in PARAM_KEYS}
    for k in ("harmonic_mode", "warmup"):
        params[k] = str(params[k])
    for k in ("num_harmonics", "batch_size", "epochs", "early_stopping_patience"):
        params[k] = int(float(params[k]))
    for k in ("harmonic_mask_strength", "lambda_adv", "grl_lambda", "learning_rate",
              "weight_decay", "gamma"):
        params[k] = float(params[k])
    return {"trial_id": str(best["trial_id"]), "stage": str(best["stage"]),
            "val_macro_f1": float(best["val_macro_f1"]), **params}


def prune_weights(df: pd.DataFrame, stage: str, keep_k: int, path: Path) -> pd.DataFrame:
    sub = df[(df["stage"] == stage) & (df["status"] == "completed")].copy()
    if sub.empty:
        return df
    sub["val_macro_f1"] = pd.to_numeric(sub["val_macro_f1"], errors="coerce")
    keep_ids = set(sub.sort_values("val_macro_f1", ascending=False).head(keep_k)["trial_id"])
    for _, r in sub.iterrows():
        wdir = ROOT / str(r["weight_dir"]) if r.get("weight_dir") else None
        if not wdir:
            continue
        if str(r["trial_id"]) not in keep_ids:
            for name in ("best_model.pth", "last_model.pth"):
                f = wdir / name
                if f.is_file():
                    f.unlink()
            df.loc[df["trial_id"] == r["trial_id"], "weight_kept"] = False
    return df


# --------------------------------------------------------------------------- #
# Stage drivers
# --------------------------------------------------------------------------- #
def make_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    s = cfg["search"]
    out_root = ROOT / s.get("output_root", "reports/final/hapa_search")
    ckpt_root = ROOT / s.get("trial_ckpt_root", "checkpoints/baselines/hapa_search")
    return {
        "out_root": out_root,
        "configs": out_root / "configs",
        "trials": out_root / "trials",
        "master": out_root / "hapa_search_master.csv",
        "ckpt_root": ckpt_root,
        "best_model": ROOT / s.get("best_model_dir", "checkpoints/production/hapa_best"),
    }


def run_stage(
    stage: str,
    trials: list[dict[str, Any]],
    cfg: dict[str, Any],
    paths: dict[str, Path],
    dry_run: bool,
    resume: bool,
    limit: int | None,
    max_epochs: int | None,
) -> pd.DataFrame:
    keep_k = int(cfg["search"].get("keep_top_k_weights", 3))
    df = load_master(paths["master"])
    if limit:
        trials = trials[:limit]
    for i, params in enumerate(trials, start=1):
        tid = params["trial_id"]
        if resume and not df.empty:
            prev = df[df["trial_id"] == tid]
            if not prev.empty and str(prev.iloc[0]["status"]) == "completed":
                print(f"[skip] {tid} already completed")
                continue
        print(f"[stage {stage}] {i}/{len(trials)} {tid} :: {params.get('note','')}")
        row = run_trial(params, cfg, paths, dry_run, max_epochs)
        if dry_run:
            df = upsert_master(df, row, paths["master"])
            continue
        df = upsert_master(df, row, paths["master"])
        print(f"    -> status={row.get('status')} val_macro_f1={row.get('val_macro_f1')}")
    if not dry_run:
        df = prune_weights(df, stage, keep_k, paths["master"])
        df.to_csv(paths["master"], index=False)
        write_leaderboard(df, stage, paths["out_root"] / f"stage_{stage}_leaderboard.csv")
    return df


def stage_c(cfg: dict[str, Any], paths: dict[str, Path], dry_run: bool) -> None:
    df = load_master(paths["master"])
    best = completed_best(df, ["a", "b"])
    if best is None:
        print("[stage c] no completed trial in stage a/b; run a/b first.")
        return
    print(f"[stage c] refit best={best['trial_id']} (val_macro_f1={best['val_macro_f1']:.4f})")
    params = {k: best[k] for k in PARAM_KEYS}
    params["stage"] = "c"
    params["trial_id"] = "hapa_best"
    params["note"] = f"refit_of:{best['trial_id']}"
    for extra in ("backbone_name", "pretrained", "embedding_dim", "input_mode",
                  "use_zone_adversary", "piano_loss"):
        params[extra] = base_params(cfg)[extra]

    best_dir = paths["best_model"]
    cfg_path = paths["configs"] / "hapa_best.yaml"
    write_trial_config(params, cfg, cfg_path)
    if dry_run:
        print(f"[stage c] (dry-run) would refit -> {_rel(best_dir)} using {_rel(cfg_path)}")
        return
    best_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "scripts/train_hapa_full.py",
        "--config", _rel(cfg_path),
        "--experiment-name", "hapa_best",
        "--output-dir", _rel(best_dir),
    ]
    t0 = time.time()
    subprocess.run(cmd, cwd=str(ROOT))
    dt = time.time() - t0
    final = read_best_val_row(best_dir / "train_log.csv")
    meta = {
        "model_type": "hapa_full",
        "source_trial": best["trial_id"],
        "source_stage": best["stage"],
        "selection_metric": cfg["search"].get("metric", "val_macro_f1"),
        "hyperparameters": {k: params[k] for k in PARAM_KEYS},
        "final_val_metrics": final or {},
        "train_time_sec": round(dt, 1),
        "config_path": _rel(cfg_path),
        "weight_path": _rel(best_dir / "best_model.pth"),
        "created_at": _now(),
    }
    (best_dir / "checkpoint_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    row = {"stage": "c", "trial_id": "hapa_best", **{k: params.get(k) for k in PARAM_KEYS}}
    row.update({
        "status": "completed" if final else "failed",
        "train_time_sec": round(dt, 1),
        "timestamp": _now(),
        "config_path": _rel(cfg_path),
        "train_log_path": _rel(best_dir / "train_log.csv"),
        "weight_dir": _rel(best_dir),
        "weight_kept": (best_dir / "best_model.pth").is_file(),
        "note": params["note"],
    })
    if final:
        row.update(final)
    df = upsert_master(df, row, paths["master"])
    (paths["out_root"] / "hapa_search_best_config.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[stage c] done -> {_rel(best_dir)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Three-stage HAPA hyperparameter search.")
    parser.add_argument("--config", type=str, default="configs/hapa_search.yaml")
    parser.add_argument("--stage", choices=["a", "b", "c", "all"], default="all")
    parser.add_argument("--dry-run", action="store_true",
                        help="Generate trial configs + plan tables without training.")
    parser.add_argument("--resume", action="store_true", default=True,
                        help="Skip trials already marked completed (default on).")
    parser.add_argument("--no-resume", dest="resume", action="store_false")
    parser.add_argument("--limit", type=int, default=None,
                        help="Run only the first N trials of a stage (for a small test).")
    parser.add_argument("--max-epochs", type=int, default=None,
                        help="Cap epochs per trial (for a quick range-sanity run).")
    args = parser.parse_args()

    cfg = load_yaml(ROOT / args.config)
    paths = make_paths(cfg)
    paths["out_root"].mkdir(parents=True, exist_ok=True)

    if args.stage in ("a", "all"):
        trials_a = expand_stage_a(cfg)
        print(f"[stage a] {len(trials_a)} trials")
        run_stage("a", trials_a, cfg, paths, args.dry_run, args.resume, args.limit, args.max_epochs)

    if args.stage in ("b", "all"):
        df = load_master(paths["master"])
        best_a = completed_best(df, ["a"])
        if best_a is None:
            if args.dry_run:
                print("[stage b] (dry-run) needs completed stage-a results to materialize; "
                      "run stage a first. Fine-search axes are documented in HAPA_SEARCH_PLAN.md.")
            else:
                print("[stage b] no completed stage-a trials; run stage a first.")
        else:
            trials_b = build_stage_b(cfg, best_a)
            print(f"[stage b] {len(trials_b)} trials around C*={best_a['trial_id']} "
                  f"(mode={best_a['harmonic_mode']}, num_harmonics={best_a['num_harmonics']})")
            run_stage("b", trials_b, cfg, paths, args.dry_run, args.resume, args.limit, args.max_epochs)

    if args.stage in ("c", "all"):
        stage_c(cfg, paths, args.dry_run)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
