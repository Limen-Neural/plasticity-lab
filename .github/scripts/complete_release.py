"""Tag-only completion by immutable Linear release ID."""

import os
import re

from linear_pipeline import TARGET, graphql

RELEASED_STAGE = "3db138c8-319f-4c1f-8d94-1242aa9d924c"
UPDATE = """
mutation CompleteRelease($id: String!, $input: ReleaseUpdateInput!) {
  releaseUpdate(id: $id, input: $input) {
    success
    release { id name version url commitSha stage { id type } }
  }
}
"""


def complete(release_id, sha):
    if release_id != TARGET["id"]:
        raise SystemExit("Missing or mismatched preflight release ID")
    if not re.fullmatch("[0-9a-f]{40}", sha):
        raise SystemExit("Missing or invalid preflight SHA")
    key = os.environ.get("LINEAR_RELEASE_UPDATE_KEY")
    if not key:
        raise SystemExit("ID-bound completion requires LINEAR_RELEASE_UPDATE_KEY")
    variables = {
        "id": release_id,
        "input": {"stageId": RELEASED_STAGE, "commitSha": sha},
    }
    verify_completion(graphql(key, UPDATE, variables), sha)


def verify_completion(response, sha):
    if response.get("errors"):
        raise SystemExit("Linear returned GraphQL errors during completion")
    result = response["data"]["releaseUpdate"]
    expected = {
        **TARGET,
        "commitSha": sha,
        "stage": {"id": RELEASED_STAGE, "type": "completed"},
    }
    if not result["success"] or result["release"] != expected:
        raise SystemExit("Linear did not confirm the exact completed release")


if __name__ == "__main__":
    complete(os.environ["VERIFIED_ID"], os.environ["VERIFIED_SHA"])
