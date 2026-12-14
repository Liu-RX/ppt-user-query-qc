"""Evaluate the first real user request in each PPT trajectory JSONL row."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
import os
from pathlib import Path
import re
import tempfile

from api_eval import EvalClient, EvaluationError
from rules import classify, strip_wrappers


WRAPPER = re.compile(
    r"<(?P<tag>environment_context|system-reminder|agentsMd|agentMd)\b[^>]*>.*?</(?P=tag)\s*>",
    re.IGNORECASE | re.DOTALL,
)
UNCLOSED_WRAPPER = re.compile(r"^<(?:environment_context|system-reminder|agentsMd|agentMd)\b", re.IGNORECASE)
SENTINELS = {"task_done", "任务完成【task_done】"}


def content_text(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"] for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def extract_real_user_content(messages):
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        raw = content_text(message.get("content"))
        if raw.lstrip().lower().startswith("# agentsmd"):
            continue
        text = strip_wrappers(WRAPPER.sub("", raw))
        if text and text.lower() not in SENTINELS and not UNCLOSED_WRAPPER.match(text):
            return text, index
    return None, None


def evaluate_row(item, client):
    line, raw = item
    result = {
        "src_line": line,
        "row_sha256": sha256(raw.rstrip(b"\r\n")).hexdigest(),
    }
    try:
        record = json.loads(raw)
    except (ValueError, RecursionError):
        return dict(result, decision="pending", reason="invalid_json")
    if not isinstance(record, dict) or not isinstance(record.get("messages"), list):
        return dict(result, decision="pending", reason="invalid_messages")

    query, index = extract_real_user_content(record["messages"])
    if query is None:
        return dict(result, decision="rejected", reason="missing_user_query")
    try:
        query_bytes = query.encode("utf-8")
    except UnicodeEncodeError:
        return dict(result, decision="pending", reason="invalid_user_text")
    rules = classify(query)
    result.update(
        user_message_index=index,
        query_sha256=sha256(query_bytes).hexdigest(),
        rule_hits=rules["rules"],
        rule_label=rules["label"],
    )
    if client is None:
        return dict(result, decision="pending", reason="rules_only")

    try:
        grade = client.evaluate(query)
    except EvaluationError as exc:
        return dict(result, decision="pending", reason="api_error", api_error=str(exc))
    selected = grade["quality"] >= 50 and grade["scores"]["e2"] == grade["scores"]["e5"] == 0
    return dict(result, **grade, model=client.model, decision="selected" if selected else "rejected")


def run(source, output, client, workers):
    if output.exists():
        raise FileExistsError(f"结果文件已存在：{output}")
    counts = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as rows, tempfile.NamedTemporaryFile(
        mode="w", dir=output.parent, encoding="utf-8", newline="\n", suffix=".tmp", delete=False,
    ) as dest:
        temporary = Path(dest.name)
        try:
            records = ((line, raw) for line, raw in enumerate(rows, 1) if raw.strip())
            with ThreadPoolExecutor(max_workers=workers) as pool:
                while batch := list(islice(records, workers * 4)):
                    for result in pool.map(lambda item: evaluate_row(item, client), batch):
                        dest.write(json.dumps(result, ensure_ascii=False) + "\n")
                        counts[result["decision"]] += 1
            dest.close()
            os.link(temporary, output)
        finally:
            dest.close()
            temporary.unlink()
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="trajectory JSONL file")
    parser.add_argument("--output", type=Path, required=True, help="new decision JSONL file")
    parser.add_argument("--no-api", action="store_true", help="extract and record rule hits offline")
    parser.add_argument("--workers", type=int, default=4, help="maximum parallel evaluations")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    try:
        client = None if args.no_api else EvalClient()
        counts = run(args.input, args.output, client, args.workers)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps({key: counts[key] for key in ("selected", "rejected", "pending")}))
    return 2 if not args.no_api and counts["pending"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
