"""离线回归。全新 Python 进程内运行，独立临时数据库，输出可比的分项指标。"""

import argparse
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]


def measure(retriever, rows, mode, gate, topic_check=True):
    ranks = []
    rejected = []
    latency = []
    failures = []
    for q, src, heading in rows:
        t = perf_counter()
        hits = retriever.retrieve(
            q, top_k=3, mode=mode, gate=gate, topic_check=topic_check
        )
        latency.append((perf_counter() - t) * 1000)
        if src:
            rank = next(
                (
                    i
                    for i, h in enumerate(hits, 1)
                    if h.metadata["source"] == src
                    and h.metadata["heading"].startswith(heading)
                ),
                0,
            )
            ranks.append(rank)
            passed = rank == 1
        else:
            rejected.append(not hits)
            passed = not hits
        if not passed:
            failures.append(
                {
                    "query": q,
                    "expected": heading,
                    "actual": [h.metadata["heading"] for h in hits],
                }
            )
    return {
        "hit@1": mean(r == 1 for r in ranks),
        "recall@3": mean(r > 0 for r in ranks),
        "mrr@3": mean(1 / r if r else 0 for r in ranks),
        "reject_rate": mean(rejected),
        "mean_ms": round(mean(latency), 3),
        "errors_at_1": failures,
    }


def benchmark(cases):
    from app.agents.supervisor import SupervisorAgent
    from app.rag.retriever import get_retriever

    retriever = get_retriever()
    retriever.build_index()
    rows = cases["retrieval"]
    report = {
        "retrieval": {},
        "answerable": sum(bool(row[1]) for row in rows),
        "total": len(rows),
    }
    for mode, gate in [
        ("dense", False),
        ("bm25", False),
        ("rrf", False),
        ("bm25", True),
        ("rrf", True),
    ]:
        report["retrieval"][mode + ("+gate" if gate else "")] = measure(
            retriever, rows, mode, gate
        )
    extra = json.loads((ROOT / "evaluation/challenge.json").read_text(encoding="utf-8"))
    report["challenge"] = {
        m: measure(retriever, extra, m, True) for m in ("bm25", "rrf")
    }
    report["challenge"]["rrf_without_topic"] = measure(
        retriever, extra, "rrf", True, False
    )
    agent = SupervisorAgent()
    routing = []
    success = []
    emergency = []
    failures = []
    for i, turns in enumerate(cases["dialogues"]):
        passed = True
        for q, target, status in turns:
            result = agent.chat(f"eval-{i}", q)
            routing.append(result.handled_by == target)
            match = routing[-1] and result.status == status
            if target == "triage" and status == "handoff_required":
                emergency.append(match)
            if not match:
                failures.append(
                    {
                        "case": i,
                        "expected": [target, status],
                        "actual": [result.handled_by, result.status],
                    }
                )
            passed &= match
        success.append(passed)
    report["agent"] = {
        "turns": len(routing),
        "sessions": len(success),
        "route_accuracy": mean(routing),
        "session_pass": mean(success),
        "urgent_recall": mean(emergency),
        "failures": failures,
    }
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true", help="固定样例集最低回归线")
    args = parser.parse_args()
    cases = json.loads((ROOT / "evaluation/cases.json").read_text(encoding="utf-8"))
    with TemporaryDirectory() as d:
        os.environ.update(
            LLM_PROVIDER="mock",
            EMBEDDING_PROVIDER="hash",
            EMBEDDING_DIM="512",
            KNOWLEDGE_DIR=str(ROOT / "data/knowledge"),
            VECTOR_STORE_PATH=str(Path(d) / "vectors.json"),
            CLINIC_DB_PATH=str(Path(d) / "clinic.db"),
            REACT_MAX_ITERATIONS="5",
        )
        result = benchmark(cases)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    for name, metrics in result["retrieval"].items():
        print(
            name,
            " ".join(
                f"{k}={v:.3f}"
                for k, v in metrics.items()
                if isinstance(v, (float, int))
            ),
        )
    for mode, m in result["challenge"].items():
        print(
            "challenge",
            mode,
            "recall@3",
            round(m["recall@3"], 3),
            "reject_rate",
            round(m["reject_rate"], 3),
        )
    print(result["agent"])
    if args.check:
        m = result["retrieval"]["rrf+gate"]
        if (
            m["recall@3"] < 0.75
            or m["reject_rate"] < 0.875
            or result["agent"]["session_pass"] < 1
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
