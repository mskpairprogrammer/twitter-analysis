"""Detached worker entry point for X trade-idea reviews."""

import sys
from pathlib import Path

from trade_ideas.stocktwits import stocktwits_analysis
from trade_ideas.stocktwits import stocktwits_rankings

if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("--launch", "--worker"):
        raise SystemExit("Usage: python -m trade_ideas.x.x_rankings --launch|--worker DATABASE JOB_ID")
    if sys.argv[1] == "--launch":
        stocktwits_analysis._spawn_worker(Path(sys.argv[2]), sys.argv[3], module="trade_ideas.x.x_rankings")
    else:
        stocktwits_rankings._run(Path(sys.argv[2]), sys.argv[3], source="x")
