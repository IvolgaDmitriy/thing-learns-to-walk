"""Exercise push event handling without contacting GitHub."""

import io
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

from push_version import main

PR = {
    "number": 8,
    "title": 'feat: add "ok" task',
    "merged_at": "2026-12-15T17:50:13Z",
    "base": {"ref": "main"},
    "merge_commit_sha": "abc",
}


def response(*pulls):
    return io.BytesIO(json.dumps(pulls).encode())


class PushVersionTest(unittest.TestCase):
    def run_push(self, *responses):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "output"
            env = {
                "GITHUB_OUTPUT": str(output),
                "GITHUB_STEP_SUMMARY": str(Path(directory) / "summary"),
                "GITHUB_API_URL": "https://api.github.com",
                "GITHUB_REPOSITORY": "owner/repo",
                "GITHUB_SHA": "abc",
                "GH_TOKEN": "test",
            }
            with (
                patch.dict(os.environ, env),
                patch("push_version.time.sleep"),
                patch("push_version.urlopen", side_effect=responses) as fetch,
            ):
                main()
            self.assertEqual(
                fetch.call_args.args[0].full_url, "https://api.github.com/repos/owner/repo/commits/abc/pulls"
            )
            return output.read_text()

    def test_delayed_merge(self):
        self.assertEqual(self.run_push(response(), response(PR)), "number=8\nbump=minor\n")

    def test_ci_title(self):
        self.assertEqual(self.run_push(response(PR | {"title": "ci: update workflow"})), "number=8\nbump=none\n")

    def test_direct_push(self):
        self.assertEqual(self.run_push(response(), response(), response()), "number=\nbump=none\n")

    def test_ignore_unmerged_other_branch_and_other_merge_commit(self):
        unrelated = [PR | {"merged_at": None}, PR | {"base": {"ref": "dev"}}, PR | {"merge_commit_sha": "def"}]
        self.assertEqual(self.run_push(*(response(*unrelated) for _ in range(3))), "number=\nbump=none\n")

    def test_api_failure_is_not_a_direct_push(self):
        with self.assertRaises(URLError):
            self.run_push(*[URLError("unavailable")] * 3)

    def test_ambiguous_merge_fails(self):
        with self.assertRaisesRegex(ValueError, "Multiple merged"):
            self.run_push(response(PR, PR | {"number": 9}))

    def test_invalid_title_fails(self):
        with self.assertRaisesRegex(ValueError, "Use a title"):
            self.run_push(response(PR | {"title": "bad title"}))
