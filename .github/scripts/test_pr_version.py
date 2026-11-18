"""Check version selection without installing the training dependencies."""

import unittest

from pr_version import version_bump


class PrVersionTest(unittest.TestCase):
    def test_version_selection(self):
        cases = {
            "fix: correct contact detection": "patch",
            "perf(train): speed up setup": "patch",
            "refactor: simplify code": "patch",
            "feat: add a task": "minor",
            "feat(policy)!: change observations": "major",
            "docs!: change documented interface": "major",
            "docs: describe setup": "none",
            "test: cover configuration": "none",
            "ci: add checks": "none",
            "build: adjust packaging": "none",
            "chore: initialize project at v0.1.0": "none",
        }
        for title, expected in cases.items():
            with self.subTest(title=title):
                self.assertEqual(version_bump(title), expected)

    def test_invalid_titles(self):
        for title in ("", "Update README", "feat: ", "feat:missing space", "feature: add task", "feat: a\nfix: b"):
            with self.subTest(title=title), self.assertRaises(ValueError):
                version_bump(title)


if __name__ == "__main__":
    unittest.main()
