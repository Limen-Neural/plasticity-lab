"""Read-only preflight for the plasticity-lab Linear release pipeline."""

import json
import os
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
    id name version url archivedAt completedAt stage { name type }
  }
}
"""


def read_pipeline():
    key = os.environ.get("LINEAR_ACCESS_KEY")
    if not key:
        raise SystemExit("Missing Linear pipeline access key")
    return graphql(key, QUERY, {"limit": LIMIT})


def graphql(key, query, variables):
    request = urllib.request.Request(
        "https://api.linear.app/graphql",
        data=json.dumps({"query": query, "variables": variables}).encode(),
        headers={"Content-Type": "application/json"},
    )
    request.add_unredirected_header("Authorization", key)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.load(response)
    except (OSError, ValueError):
        raise SystemExit("Linear release request failed") from None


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
    # Match every field requested by PlannedRelease, including both timestamps.
    expected = {
        **TARGET,
        "stage": {"name": "Planned", "type": "planned"},
        "archivedAt": None,
        "completedAt": None,
    }
    if release != expected:
        raise SystemExit("Linear record does not match the exact Planned release")
