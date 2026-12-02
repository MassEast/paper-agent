"""Fill the local arXiv copy (app/arxiv_oai.py) over OAI-PMH. Run as a one-off k8s Job (kq submit) or locally.

  --since 2026-10-01   everything arXiv changed since that day (papers first submitted since then are then all
                       there, so crawls of windows from that day on use the copy); later the nightly run and
                       crawls keep it up to date (arxiv_oai.harvest_new)
  --full               everything older than the copy's start (~2,300 requests, ~8 h); then every window works.
                       Run again after a failure: it goes on from the newest date it stored

Both can be given; --since runs first. Progress per page, a summary at the end.
"""
import argparse
import os
import sys
import time
from datetime import date, datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app import arxiv_oai  # noqa: E402


def say(msg: str) -> None:
    print(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} {msg}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--since", type=date.fromisoformat)
    ap.add_argument("--full", action="store_true")
    args = ap.parse_args()
    if not args.since and not args.full:
        ap.error("give --since DATE and/or --full")
    say(f"copy: {arxiv_oai.mirror_path()}, state before: {arxiv_oai.state()}")
    t0 = time.time()

    if args.since:
        with arxiv_oai.file_lock(blocking=True):
            started = datetime.now(timezone.utc)
            n = arxiv_oai.harvest(args.since, progress=say)
            with arxiv_oai.connect() as conn:
                st = arxiv_oai.state()
                if not st.get("covered_from") or date.fromisoformat(st["covered_from"]) > args.since:
                    arxiv_oai._set_state(conn, "covered_from", args.since.isoformat())
                arxiv_oai._set_state(conn, "harvested_through", started.date().isoformat())
                arxiv_oai._set_state(conn, "harvested_at", started.isoformat())
        say(f"--since {args.since}: {n:,} records")

    if args.full:
        until = arxiv_oai.covered_from()
        if until is None:
            sys.exit("--full needs a copy that already has its recent part (run --since first)")
        resume = arxiv_oai.full_resume_from(until)
        if resume:
            say(f"--full: going on from {resume} (an earlier --full stopped there)")
        n = arxiv_oai.harvest(resume, until=until, progress=say)
        arxiv_oai.mark_full(until)
        say(f"--full up to {until}: {n:,} records")

    with arxiv_oai.connect() as conn:
        rows = conn.execute("SELECT COUNT(*), MIN(created), MAX(created) FROM papers").fetchone()
    size = os.path.getsize(arxiv_oai.mirror_path()) / 1e9
    say(f"DONE in {(time.time() - t0) / 60:.0f} min: {rows[0]:,} papers in the copy, submitted {rows[1]}..{rows[2]}, "
        f"{size:.1f} GB; crawls use it for windows from {arxiv_oai.covered_from()}; state {arxiv_oai.state()}")


if __name__ == "__main__":
    main()
