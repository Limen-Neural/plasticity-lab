# Release process

Version 0.3.0 is already published. This checklist qualifies the unpublished
0.4.0 candidate with Neuromod 0.8 and optional Limbic Critic 0.4.
Run it from a clean checkout of the exact commit intended for release.

Capture the release checkout before running any step:

```bash
release_repo=$(git rev-parse --show-toplevel)
cd "$release_repo"
test -z "$(git status --porcelain)"
```

## 1. Confirm the release manifest

Choose an unused crates.io version, set it in `Cargo.toml`, and run
`cargo update -w` to refresh the workspace package entry in `Cargo.lock`.
Before packaging, update the README examples to use the chosen version and its
matching sibling requirements, and move the release notes into a versioned
CHANGELOG section. Record the actual publication date after the release.
Commit these edits with the version and lockfile before qualifying the archive.

The candidate uses the following registry requirements. The published 0.3.0
release uses neuromod 0.7 and limbic-critic 0.3.

```toml
neuromod = "0.8"
limbic-critic = { version = "0.4", optional = true }
```

Keep `default = []`; `critic` and `wasm-js` remain opt-in. Do not substitute
git, path, or placeholder-version dependencies to make a package check pass.

## 2. Run the locked validation suite

```bash
cargo fmt --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked
cargo test --locked --all-features
RUSTDOCFLAGS="-D warnings" cargo doc --locked --no-deps --all-features
cargo deny --locked check
```

The locked default and all-feature tests are both required: `critic` is
optional and therefore absent from the default build.

## 3. Inspect and qualify the package

```bash
cargo package --locked --list --all-features
cargo package --locked --all-features
cargo publish --dry-run --locked --all-features
```

Review the list before packaging. It must contain the explicit release files:
`src/**`, `examples/**`, `tests/**`, `Cargo.toml`, `Cargo.lock`, `README.md`,
`CHANGELOG.md`, the root license files, `LICENSES/**`, and `REUSE.toml`.
The all-feature commands qualify the optional `limbic-critic` bridge against
its immutable registry release.

## 4. Test the archive that Cargo produced

Use a fresh temporary directory; do not test against this checkout. Derive the
archive path and package version from Cargo metadata so the command remains
correct for the final package version:

```bash
archive_dir=$(cargo metadata --no-deps --format-version 1 | \
  jq -r '.target_directory + "/package"')
package_stem=$(cargo metadata --no-deps --format-version 1 | \
  jq -r '.packages[] | select(.name == "plasticity-lab") | "\(.name)-\(.version)"')
release_tmp=$(mktemp -d)
tar -xzf "$archive_dir/$package_stem.crate" -C "$release_tmp"
(
  cd "$release_tmp/$package_stem"
  cargo test --locked
  cargo test --locked --all-features
)
```

The archive tests catch files that compiled in the repository but were omitted
from the package.

## 5. Run an independent extracted-package consumer smoke test

From another empty temporary directory, create a small consumer whose manifest
uses the extracted package and matches the registry sibling requirements in
its `Cargo.toml`:

```toml
[dependencies]
plasticity-lab = { path = "../plasticity-lab-<version>" }
neuromod = "0.8"
```

Point the path at the directory extracted in step 4. Add a minimal program
that passes a consumer-created `neuromod::SpikingNetwork` to
`PlasticityTrainer::train_step`. First run `cargo check` to create the consumer's
lockfile, then run `cargo check --locked`. For the optional bridge, add
`limbic-critic = "0.4"`, enable `plasticity-lab`'s `critic` feature, and pass
a consumer-created `ModulatorVector` to `plasticity_lab::to_neuromodulators`.
Run both checks again. This validates the consumer-facing
archive with registry-resolved siblings before publishing the candidate.

## 6. Publish the qualified candidate

Merge the candidate onto `main` and rerun steps 2–5 from that clean checkout.
Record the exact commit and candidate version immediately after qualification:

```bash
qualified_commit=$(git -C "$release_repo" rev-parse HEAD)
if release_version=$(
  set -o pipefail
  cargo metadata --manifest-path "$release_repo/Cargo.toml" --no-deps --format-version 1 |
    jq -er '.packages[] | select(.name == "plasticity-lab") | .version | select(type == "string" and length > 0)'
); then
  release_tag="v$release_version"
else
  unset release_version release_tag
  printf '%s\n' 'Could not determine the candidate version. Stop before publishing.' >&2
fi
```

Before publishing or tagging, run the read-only **Linear release sync**
from the reviewed workflow on `main`. Supply the qualified commit explicitly.
No tag needs to exist yet.

```bash
gh workflow run linear-release.yml --ref main -f tag="$release_tag" \
  -f candidate_ref="$qualified_commit" -f dry_run=true
```

Wait for success and record the run URL. Check the summary for the exact
`qualified_commit`, pipeline `plasticity-lab`, version `0.4.0`, and
[Planned release](https://linear.app/rpd-34/pipeline/plasticity-lab/release/plasticity-lab-40583545416f)
(`ab632a08-00ba-4aed-8926-899ec94a96b7`). Stop on any mismatch, missing
evidence, or failure. Repeat for any new candidate. A published GitHub Release
reruns the verifier from `main` against the immutable event SHA. Manual
completion from `main` requires `dry_run=false`, tag `v0.4.0`, and no candidate
override. Both paths read the tagged checkout as data only.

Preflight uses the pipeline's `LINEAR_ACCESS_KEY`. That key can only complete
by version, so completion requires a separate GitHub Actions secret,
`LINEAR_RELEASE_UPDATE_KEY`, with Linear API permission to update the release
by ID. Restrict its access to the release team. Without it, completion stops
before writing. The workflow sets the verified release's stage to Released
and records the verified SHA. It never falls back to a version lookup. For future
versions, review and update both the workflow tag and the verifier's target.

Before publishing, return to the original clean checkout and verify that the
**qualified commit** has not moved locally or on `origin/main`:

```bash
(
  set -euo pipefail
  cd "$release_repo"
  git fetch origin main
  test "$(git branch --show-current)" = "main"
  test -z "$(git status --porcelain)"
  test "$(git rev-parse HEAD)" = "$qualified_commit"
  test "$(git rev-parse origin/main)" = "$qualified_commit"
  test -n "${release_version:-}"
  test "${release_tag:-}" = "v$release_version"
  cargo publish --locked --all-features
  git tag -s "$release_tag" "$qualified_commit" -m "$release_tag"
  git push origin "$release_tag"
)
```

Finally, verify the crates.io page and the docs.rs build with all features,
then repeat step 5 using the exact newly published `release_version` from
crates.io in place of the local path. Keep the sibling requirements from the
qualified candidate. After publication succeeds, record the actual publication
date in the changelog. Create the GitHub
Release for the tag and verify the Linear release sync succeeds.
