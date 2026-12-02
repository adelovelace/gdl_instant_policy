"""Push a completed or in-progress log.jsonl into Weights & Biases.

Needed because W&B logging was added after the first variant had already
started: its curve exists only in log.jsonl. Rather than lose it or restart a
10-hour run, the metrics are replayed into a run with a deterministic id, so
the four variants can still be compared on one set of axes.

Safe to re-run. The run id is derived from variant+job, and the last step
already pushed is kept in the run summary, so a second pass appends only new
points instead of duplicating the curve.

    python3 scripts/backfill_wandb.py --log checkpoints/baseline/log.jsonl \
        --variant baseline --job 38822
"""

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--job", default="local")
    ap.add_argument("--config", default="wandb.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    conf = json.loads(Path(args.config).read_text()) if Path(args.config).exists() else {}
    records = []
    with open(args.log) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass  # a half-written final line while training is live
    records.sort(key=lambda r: r["step"])
    if not records:
        print(f"no records in {args.log}")
        return 1
    print(f"{len(records)} records, steps {records[0]['step']}..{records[-1]['step']}")
    if args.dry_run:
        return 0

    import wandb

    run_id = f"backfill-{args.variant}-{args.job}"
    run = wandb.init(
        entity=conf.get("entity") or None,
        project=conf.get("project", "instant-policy-gdl"),
        group=conf.get("group", "four-variant-study"),
        id=run_id, name=f"{args.variant}-{args.job}", job_type=args.variant,
        resume="allow",
        config={"variant": args.variant, "backfilled": True, "job": args.job},
    )
    already = int(run.summary.get("_backfilled_to", 0) or 0)
    pushed = 0
    for rec in records:
        step = int(rec["step"])
        if step <= already:
            continue
        run.log({k: v for k, v in rec.items() if k != "step"}, step=step)
        pushed += 1
    run.summary["_backfilled_to"] = records[-1]["step"]
    url = run.url
    run.finish()
    print(f"pushed {pushed} new points (skipped {len(records)-pushed} already present)")
    print(f"URL: {url}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
