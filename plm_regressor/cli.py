#!/usr/bin/env python3
"""PLM-Regressor command line: ``plm_regressor {train,predict,embed,gui,list}``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional


def _cmd_train(args) -> int:
    from .config import RunConfig
    from .train import run_training

    run_training(RunConfig.from_yaml(args.config))
    return 0


def _cmd_predict(args) -> int:
    from .predict import rerank_predictions, score_candidates_from_run

    if bool(args.run_dir) == bool(args.pred_csv):
        raise SystemExit("Provide exactly one of --run-dir or --pred-csv")
    if args.run_dir:
        if not args.candidate_csv:
            raise SystemExit("--candidate-csv is required with --run-dir")
        score_candidates_from_run(
            run_dir=args.run_dir, candidate_csv=args.candidate_csv,
            predict_seq_col=args.predict_seq_col, candidate_embedding_dir=args.candidate_embedding_dir,
            top_n=args.top_n, ascending=args.ascending,
        )
    else:
        rerank_predictions(args.pred_csv, top_n=args.top_n, ascending=args.ascending)
    return 0


def _parse_sites(raw: Optional[str]) -> Optional[List[int]]:
    """``--sites 39,41,54`` is 1-based (biologist convention) -> 0-based indices."""
    if not raw:
        return None
    sites = [int(tok) for tok in raw.replace(" ", "").split(",") if tok]
    bad = [s for s in sites if s < 1]
    if bad:
        raise SystemExit(f"--sites is 1-based; got {bad}")
    return [s - 1 for s in sites]


def _parse_region(raw: Optional[str]):
    """``--region 100-150`` is 1-based inclusive -> 0-based half-open."""
    if not raw:
        return None
    try:
        start, stop = (int(x) for x in raw.replace(" ", "").split("-", 1))
    except ValueError:
        raise SystemExit("--region must look like START-STOP (1-based, inclusive)")
    if start < 1 or stop < start:
        raise SystemExit(f"--region {raw} is not a valid 1-based inclusive range")
    return (start - 1, stop)


def _cmd_embed(args) -> int:
    from .embeddings.extract import extract_from_csv

    paths, n_new, n_cached = extract_from_csv(
        plm_name=args.plm, input_csv=args.input_csv, seq_col=args.seq_col,
        output_npz=args.output_npz, batch_size=args.batch_size, force_cpu=args.cpu,
        poolings=args.pooling, wt_sequence=args.wt_sequence, layer=args.layer,
        sites=_parse_sites(args.sites), window=args.window,
        region=_parse_region(args.region), lse_tau=args.lse_tau,
    )
    print(f"{n_new} computed, {n_cached} reused from cache")
    for path in paths:
        print(f"Wrote {path}")
    return 0


def _cmd_gui(args) -> int:
    import subprocess

    app = Path(__file__).resolve().parent.parent / "app.py"
    if not app.exists():
        raise SystemExit(f"GUI app not found at {app}")
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(app)])


def _cmd_list(args) -> int:
    from .embeddings.extract import POOLERS
    from .registry import available_models, available_plms, MODEL_REGISTRY, PLM_REGISTRY

    print("Models (available):", ", ".join(available_models()))
    print("Models (all):", ", ".join(MODEL_REGISTRY))
    print("pLMs (available):", ", ".join(available_plms()))
    print("pLMs (all):", ", ".join(PLM_REGISTRY))
    print("\nPoolings:")
    for name, spec in POOLERS.items():
        needs = [n for n, on in (("wt", spec.needs_wt), ("cls", spec.needs_cls),
                                 ("sites", spec.needs_sites), ("region", spec.needs_region)) if on]
        suffix = f"  [needs: {', '.join(needs)}]" if needs else ""
        print(f"  {name:<12} {spec.doc.splitlines()[0] if spec.doc else ''}{suffix}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="plm-regressor", description="General seq->property regression framework")
    sub = p.add_subparsers(dest="command", required=True)

    pt = sub.add_parser("train", help="Train from a RunConfig YAML")
    pt.add_argument("config")
    pt.set_defaults(func=_cmd_train)

    pp = sub.add_parser("predict", help="Score/rank candidates from a saved run")
    pp.add_argument("--run-dir")
    pp.add_argument("--candidate-csv")
    pp.add_argument("--predict-seq-col")
    pp.add_argument("--candidate-embedding-dir")
    pp.add_argument("--pred-csv")
    pp.add_argument("--top-n", type=int, default=100)
    pp.add_argument("--ascending", action="store_true")
    pp.set_defaults(func=_cmd_predict)

    pe = sub.add_parser("embed", help="Extract (and cache) pLM embeddings")
    pe.add_argument("--plm", required=True)
    pe.add_argument("--input-csv", required=True)
    pe.add_argument("--seq-col", required=True)
    pe.add_argument("--output-npz", required=True)
    pe.add_argument("--batch-size", type=int, default=8)
    pe.add_argument("--cpu", action="store_true")
    pe.add_argument(
        "--pooling", default="mean",
        help="comma-separated pooling names (see `list`). More than one writes "
             "<output>__<pooling>.npz per variant from a single forward pass.",
    )
    pe.add_argument("--wt-sequence", help="required by mutpos/mutdelta/mutglobal/window/sitedelta")
    pe.add_argument("--layer", type=int, default=-1, help="hidden layer to pool (-1 = last)")
    pe.add_argument("--sites", help="1-based positions for sitecat/sitedelta, e.g. 39,41,54")
    pe.add_argument("--window", type=int, default=5, help="+/- window around mutated sites")
    pe.add_argument("--region", help="1-based inclusive range for the region pooling, e.g. 100-150")
    pe.add_argument("--lse-tau", type=float, default=1.0, help="temperature for lse pooling")
    pe.set_defaults(func=_cmd_embed)

    pg = sub.add_parser("gui", help="Launch the Streamlit GUI")
    pg.set_defaults(func=_cmd_gui)

    pl = sub.add_parser("list", help="List available models and pLMs")
    pl.set_defaults(func=_cmd_list)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
