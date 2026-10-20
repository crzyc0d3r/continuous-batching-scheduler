import json
import subprocess
import sys
import unittest
from pathlib import Path


class CLITests(unittest.TestCase):
    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "token_scheduler", *args],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True, text=True, timeout=20,
        )

    def test_default_comparison_reports_pressure_and_output_agreement(self):
        completed = self.cli()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("ample", completed.stdout)
        self.assertIn("tight", completed.stdout)
        self.assertIn("All outputs match", completed.stdout)

    def test_json_trace_contains_allocations_preemption_and_metrics(self):
        completed = self.cli("trace", "--json")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        data = json.loads(completed.stdout)["trace"]
        self.assertEqual(data["metrics"]["replay_tokens"], 6)
        self.assertEqual(data["metrics"]["completed_requests"], 3)
        self.assertIn("blocks_before_execution", data["trace"][0])
        self.assertTrue(any(step["preemptions"] for step in data["trace"]))

    def test_readable_trace_explains_reset(self):
        completed = self.cli("trace")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("PREEMPT beta: computed 2->0", completed.stdout)
        self.assertIn("preserve 1 outputs", completed.stdout)

    def test_invalid_capacity_fails_clearly_without_success_message(self):
        completed = self.cli("trace", "--kv-blocks", "1")
        self.assertEqual(completed.returncode, 2)
        self.assertIn("exceeding capacity", completed.stderr)
        self.assertNotIn("All outputs match", completed.stdout)


if __name__ == "__main__":
    unittest.main()
