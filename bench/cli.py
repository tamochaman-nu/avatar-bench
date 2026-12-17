"""avatar-bench command line.

  bench eval  --config configs/experiments/main_3d.yaml --metrics geo_warp,fid_kid --methods P,P-2D --subjects all
  bench eval  --config ... --methods reference      # identity condition (lower bound)
  bench stats --exp main_3d --baseline P [--holm]
  bench manifest                                     # rewrite checkpoints/MANIFEST.md with sha256

Inside docker: `docker compose run --rm metrics <subcommand> ...`."""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time


def _setup_logging(log_dir: str | None) -> None:
    handlers = [logging.StreamHandler(sys.stdout)]
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(log_dir, time.strftime("%Y%m%d-%H%M%S") + ".log")))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=handlers, force=True)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="bench", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval", help="compute metrics")
    e.add_argument("--config", required=True)
    e.add_argument("--metrics", default="all", help="comma-separated metric names, or 'all'")
    e.add_argument("--methods", default="all", help="comma-separated method names, 'all', or 'reference'")
    e.add_argument("--subjects", default="all", help="comma-separated subject names, or 'all'")
    e.add_argument("--exp", default=None, help="override the config's exp")
    e.add_argument("--force", action="store_true", help="recompute even when cached")

    s = sub.add_parser("stats", help="paired tests vs. a baseline method")
    s.add_argument("--exp", required=True)
    s.add_argument("--baseline", required=True)
    s.add_argument("--results_root", default="results")
    s.add_argument("--holm", action="store_true", help="Holm-correct p-values across methods per metric")

    m = sub.add_parser("manifest", help="hash checkpoints/ and rewrite checkpoints/MANIFEST.md")
    m.add_argument("--checkpoints_root", default="checkpoints")

    a = p.parse_args(argv)
    if a.cmd == "eval":
        from bench.config import load_config
        from bench.runner import run_eval
        cfg = load_config(a.config)
        if a.exp:
            cfg["exp"] = a.exp
        _setup_logging(os.path.join(cfg["results_root"], cfg["exp"], "logs"))
        run_eval(cfg, a.metrics, a.methods, a.subjects, force=a.force)
    elif a.cmd == "stats":
        from bench.aggregate.stats import run_stats
        _setup_logging(None)
        logging.info("wrote %s", run_stats(a.results_root, a.exp, a.baseline, a.holm))
    elif a.cmd == "manifest":
        from bench.manifest import write_manifest
        _setup_logging(None)
        logging.info("wrote %s", write_manifest(a.checkpoints_root))


if __name__ == "__main__":
    main()
