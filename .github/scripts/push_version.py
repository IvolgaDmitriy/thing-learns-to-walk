"""Resolve the version change for the commit pushed to main."""

import json
import os
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

from pr_version import version_bump


def merged_pr(request: Request, sha: str) -> dict | None:
    # GitHub can deliver the push before the commit-to-PR association is visible.
    delays = (0, 2, 5)
    for attempt, delay in enumerate(delays, start=1):
        if delay:
            time.sleep(delay)
        try:
            with urlopen(request, timeout=15) as response:
                pulls = json.load(response)
        except (URLError, TimeoutError):
            if attempt == len(delays):
                raise
            continue

        matches = [
            pr for pr in pulls if pr["merged_at"] and pr["base"]["ref"] == "main" and pr["merge_commit_sha"] == sha
        ]
        if len(matches) > 1:
            raise ValueError(f"Multiple merged pull requests for {sha}")
        if matches:
            return matches[0]
    return None


def main() -> None:
    sha = os.environ["GITHUB_SHA"]
    repo = os.environ["GITHUB_REPOSITORY"]
    request = Request(
        f"{os.environ['GITHUB_API_URL']}/repos/{repo}/commits/{sha}/pulls",
        headers={"Authorization": f"Bearer {os.environ['GH_TOKEN']}"},
    )
    pr = merged_pr(request, sha)
    if pr is None:
        number, bump = "", "none"
        summary = f"No merged PR for {sha}. Skipping version change."
    else:
        number, bump = int(pr["number"]), version_bump(pr["title"])
        summary = f"Version change for PR #{number}: {bump}"

    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        print(f"number={number}\nbump={bump}", file=output)
    with Path(os.environ["GITHUB_STEP_SUMMARY"]).open("a") as output:
        print(summary, file=output)


if __name__ == "__main__":
    main()
