"""Check the candidate commit and report the verified release to GitHub Actions."""

import os
import subprocess
import sys
import tomllib

from linear_pipeline import PIPELINE_ID, TARGET, read_pipeline, verify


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
