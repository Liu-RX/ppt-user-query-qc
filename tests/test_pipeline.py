from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest

from api_eval import parse_grade
from eval_trajectories import extract_real_user_content


ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC = ROOT / "examples" / "synthetic.jsonl"


def grade(**scores):
    return {
        "label": "OK",
        "extract_task": "",
        "scores": {f"e{i}": scores.get(f"e{i}", 0) for i in range(1, 9)},
        "note": "Synthetic grade",
    }


@contextmanager
def local_api(grades):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            query = payload["messages"][1]["content"]
            requests.append(query)
            response = {"choices": [{"message": {"content": json.dumps(grades[query])}}]}
            body = json.dumps(response).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}/chat/completions", requests
        finally:
            server.shutdown()
            thread.join()


class PipelineTests(unittest.TestCase):
    def invoke(self, output, *args, env=None):
        return subprocess.run(
            [sys.executable, str(ROOT / "eval_trajectories.py"), "--input", str(SYNTHETIC),
             "--output", str(output), *args],
            capture_output=True, text=True, encoding="utf-8",
            env=dict(env if env is not None else os.environ, PYTHONIOENCODING="utf-8"), timeout=20,
        )

    def test_offline_records_match_physical_rows_and_never_select(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "report.jsonl"
            result = self.invoke(output, "--no-api")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), {"selected": 0, "rejected": 1, "pending": 3})
            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            for line, (row, record) in enumerate(zip(SYNTHETIC.read_bytes().splitlines(), records, strict=True), 1):
                self.assertEqual(record["src_line"], line)
                self.assertEqual(record["row_sha256"], sha256(row).hexdigest())
            self.assertEqual(records[0]["user_message_index"], 1)
            self.assertEqual(records[3]["reason"], "missing_user_query")
            self.assertNotEqual(self.invoke(output, "--no-api").returncode, 0)

    def test_model_round_trip_preserves_q50_and_vetoes_e2_and_missing_scores(self):
        queries = [
            extract_real_user_content(json.loads(line)["messages"])[0]
            for line in SYNTHETIC.read_bytes().splitlines()
        ]
        incomplete = grade()
        del incomplete["scores"]["e5"]
        grades = dict(zip(queries[:3], (grade(e3=2, e7=1), grade(e2=2), incomplete)))
        with local_api(grades) as (url, requests), tempfile.TemporaryDirectory() as folder:
            env = dict(os.environ, EVAL_API_URL=url, EVAL_API_MODEL="synthetic-model", EVAL_API_KEY="dummy")
            output = Path(folder) / "report.jsonl"
            result = self.invoke(output, "--workers", "2", env=env)
            self.assertEqual(result.returncode, 2, result.stderr)
            records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual((records[0]["quality"], records[0]["verdict"], records[0]["decision"]), (50, "reject", "selected"))
            self.assertEqual((records[1]["quality"], records[1]["decision"]), (79, "rejected"))
            self.assertEqual((records[2]["decision"], records[2]["reason"]), ("pending", "api_error"))
            self.assertEqual(set(requests), set(queries[:3]))
            self.assertEqual(requests.count(queries[2]), 3)

    def test_mixed_environment_message_and_real_query(self):
        query = "请解释 PPT 第 3 页的 Task_Done 标记。"
        messages = [{"role": "user", "content": f"<environment_context>metadata</environment_context>\n{query}"}]
        self.assertEqual(extract_real_user_content(messages), (query, 0))

    def test_checkpoint_and_invalid_scores_follow_production_formula(self):
        checkpoint = dict(grade(e1=4), label="CKPT")
        self.assertEqual(parse_grade(json.dumps(checkpoint))["quality"], 0)
        with self.assertRaises(ValueError):
            parse_grade(json.dumps(grade(e2=False)))


if __name__ == "__main__":
    unittest.main()
