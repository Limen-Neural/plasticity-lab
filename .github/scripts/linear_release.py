"""Read-only preflight for the plasticity-lab Linear release pipeline."""

import json
import os
import subprocess
import sys
import tomllib
import urllib.request

PIPELINE_ID = "97f54908-b560-47ca-aad0-16e1139f03d0"
TARGET = {
    "name": "plasticity-lab",
    "version": "0.4.0",
    "id": "ab632a08-00ba-4aed-8926-899ec94a96b7",
    "url": "https://linear.app/rpd-34/pipeline/plasticity-lab/release/plasticity-lab-40583545416f",
}

# Access-key queries are scoped to the same pipeline as the completion action.
# Read one snapshot. Across pages, updates can reorder and hide duplicates.
LIMIT = 100
QUERY = """
query PlannedRelease($limit: Int!) {
  releasePipelineByAccessKey { id }
  recentReleasesByAccessKey(limit: $limit, includeArchived: true) {
    id name version url archivedAt completedAt stage { name }
  }
}
"""


def read_pipeline():
    key = os.environ.get("LINEAR_ACCESS_KEY")
    if not key:
        raise SystemExit("Missing Linear pipeline access key")
    request = urllib.request.Request(
        "https://api.linear.app/graphql",
        data=json.dumps({"query": QUERY, "variables": {"limit": LIMIT}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    request.add_unredirected_header("Authorization", key)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except (OSError, ValueError):
        raise SystemExit("Linear release query failed") from None


def pipeline_releases(response):
    if response.get("errors"):
        raise SystemExit("Linear returned GraphQL errors")
    data = response["data"]
    if data["releasePipelineByAccessKey"]["id"] != PIPELINE_ID:
        raise SystemExit("Unexpected Linear pipeline")
    releases = data["recentReleasesByAccessKey"]
    if len(releases) >= LIMIT:
        raise SystemExit("Cannot establish uniqueness from a full Linear page")
    return releases


def unique_release(releases):
    matches = [r for r in releases if r["version"] == TARGET["version"]]
    if len(matches) != 1:
        raise SystemExit(f"Expected one {TARGET['version']} release, found {len(matches)}")
    return matches[0]


def verify(response):
    release = unique_release(pipeline_releases(response))
    if any(release[field] != value for field, value in TARGET.items()):
        raise SystemExit("Linear release identity mismatch")
    require_planned(release)


def require_planned(release):
    if release["archivedAt"]:
        raise SystemExit("Linear release is archived")
    if release["completedAt"]:
        raise SystemExit("Linear release is already completed")
    if release["stage"]["name"] != "Planned":
        raise SystemExit("Linear release is not Planned")


def checkout_directory(checkout):
    if checkout not in (".", "candidate"):
        raise SystemExit("Unexpected checkout directory")
    return "candidate" if checkout == "candidate" else "."


def candidate_sha(checkout):
    cwd = checkout_directory(checkout)

    # Read the committed manifest as data, without running candidate code.
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()
    manifest = subprocess.check_output(["git", "show", f"{sha}:Cargo.toml"], cwd=cwd)
    package = tomllib.loads(manifest.decode())["package"]
    if any(package[key] != TARGET[key] for key in ("name", "version")):
        raise SystemExit("Candidate manifest does not match the pinned release")

    return sha


def record_target(sha):
    summary = (
        f"Verified candidate `{sha}` for Linear pipeline `{TARGET['name']}` "
        f"(`{PIPELINE_ID}`), version `{TARGET['version']}` — "
        f"[Planned release `{TARGET['id']}`]({TARGET['url']})"
    )
    print(summary)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as output:
        print(summary, file=output)
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        for field, value in TARGET.items():
            print(f"{field}={value}", file=output)


def main(checkout, tag):
    if tag != "v" + TARGET["version"]:
        raise SystemExit("Tag does not match the pinned Linear version")
    sha = candidate_sha(checkout)
    verify(read_pipeline())
    record_target(sha)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
