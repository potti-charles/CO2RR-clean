#!/usr/bin/env python
"""One-call tag labeling for navigation.

Input per document: title + original abstract (WoS) + guidance summary.
Output: out/tags/<doc_id>.json with only ``hits`` and ``maybe`` tag ids.
There is no absent state, no review pass and no derivation.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from nav import tags, wos_excel  # noqa: E402
from nav.bridge import load_nav_settings, make_deepseek_client  # noqa: E402
from nav.budget import TokenBudget, BudgetedChatClient  # noqa: E402
from nav.index import build_index  # noqa: E402
from nav.labels import load_taxonomy  # noqa: E402
from nav.llm import CachedChatClient  # noqa: E402


def _selected(items, args):
    ranks = getattr(args, "ranks", None)
    if ranks:
        wanted = {int(x) for x in str(ranks).replace("，", ",").split(",") if x.strip()}
        out = [x for x in items if int(x["rank"]) in wanted]
    else:
        out = list(items)[max(0, int(args.start_rank) - 1):]
    if getattr(args, "limit", None) is not None:
        out = out[: int(args.limit)]
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--plan-file", default=str(HERE / "batch_test1487_plan.json"))
    p.add_argument("--xlsx", default=None)
    p.add_argument("--out", default=str(HERE / "out"))
    p.add_argument("--ranks", default=None)
    p.add_argument("--start-rank", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--force", action="store_true")
    p.add_argument("--no-index", action="store_true")
    p.add_argument("--max-inflight", type=int, default=4)
    p.add_argument("--limit-tokens", type=int, default=None)
    p.add_argument("--max-tokens", type=int, default=8192)
    args = p.parse_args(argv)

    plan = json.loads(Path(args.plan_file).read_text(encoding="utf-8"))
    items = _selected(plan["items"], args)
    print(f"[tags] selected {len(items)} docs -> load WoS workbook ...", flush=True)
    t0 = time.time()
    loaded = wos_excel.load_wos_rows(plan["items"], xlsx_path=args.xlsx or None)
    print(f"[tags] workbook matched {loaded['n_found']}/{loaded['n_plan']} in {time.time()-t0:.1f}s; missing {len(loaded['missing'])}", flush=True)
    rows = loaded["rows"]
    out = Path(args.out).expanduser().resolve()
    os.environ.setdefault("CO2RR_USAGE_JSONL", str(out / "usage" / "nav_api_usage.jsonl"))
    os.environ.setdefault("CO2RR_429_JSONL", str(out / "usage" / "429_events.jsonl"))
    settings = load_nav_settings()
    inner = make_deepseek_client(settings)
    cached = CachedChatClient(inner, out / "cache" / "llm", model=settings.model)
    budget = TokenBudget(
        limit_tokens=args.limit_tokens, max_inflight=args.max_inflight,
        ledger_path=out / "usage" / "tag_budget_ledger.jsonl",
    )
    client = BudgetedChatClient(cached, budget)
    taxonomy = load_taxonomy()
    catalog = tags.tag_catalog(taxonomy)

    def work(item):
        doc_id = str(item["doc_id"])
        wos = rows.get(doc_id)
        if wos is None:
            return {"doc_id": doc_id, "status": "failed", "error": "no_wos_row"}
        try:
            r = tags.label_document(
                out, doc_id, wos, client=client, taxonomy=taxonomy, catalog=catalog,
                max_tokens=int(args.max_tokens), force=bool(args.force),
            )
            rec = r.get("record") or {}
            return {
                "doc_id": doc_id, "status": r["status"],
                "hits": len(rec.get("hits") or []), "maybe": len(rec.get("maybe") or []),
            }
        except Exception as exc:
            return {
                "doc_id": doc_id, "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-2000:],
            }

    started = time.time()
    done = failed = 0
    results = []
    if args.workers <= 1:
        for item in items:
            r = work(item)
            results.append(r)
            done += 1
            if r["status"] == "failed":
                failed += 1
                print(f"[tags] FAIL {r['doc_id']}: {r.get('error')}", flush=True)
            else:
                print(f"[tags] {done}/{len(items)} {r['doc_id']} {r['status']} hits={r.get('hits')} maybe={r.get('maybe')}", flush=True)
    else:
        with ThreadPoolExecutor(max_workers=int(args.workers)) as pool:
            futures = {pool.submit(work, item): item for item in items}
            for fut in as_completed(futures):
                try:
                    r = fut.result()
                except Exception as exc:
                    it = futures[fut]
                    r = {"doc_id": str(it["doc_id"]), "status": "failed", "error": f"{type(exc).__name__}: {exc}"}
                results.append(r)
                done += 1
                if r["status"] == "failed":
                    failed += 1
                    print(f"[tags] FAIL {r['doc_id']}: {r.get('error')}", flush=True)
                else:
                    print(f"[tags] {done}/{len(items)} {r['doc_id']} {r['status']} hits={r.get('hits')} maybe={r.get('maybe')}", flush=True)
    summary = {
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_s": round(time.time() - started, 1),
        "selected": len(items), "failed": failed, "usage": budget.snapshot(),
        "results": results,
    }
    (out / "tags").mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    (out / "tags" / f"_run_summary_{stamp}.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("[tags] done", json.dumps({k: v for k, v in summary.items() if k != "results"}, ensure_ascii=False), flush=True)
    if not args.no_index and failed == 0:
        try:
            m = build_index(out)
            print("[tags] index", json.dumps(m, ensure_ascii=False), flush=True)
        except Exception as exc:
            print(f"[tags] index FAILED {type(exc).__name__}: {exc}", flush=True)
            return 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
