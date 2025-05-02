#!/usr/bin/env bash
# Cut a release: bump the version, tag, and push. Publishing is done by CI on
# the pushed tag (see .github/workflows/release.yml).
#
#   scripts/release.sh 0.2.0
set -euo pipefail

if [[ $# -ne 1 ]]; then
  echo "usage: scripts/release.sh <version>" >&2
  exit 1
fi

version="$1"
version_file="src/panelkit/_version.py"

echo "__version__ = \"${version}\"" > "$version_file"
git add "$version_file" CHANGELOG.md
git commit -m "chore: release v${version}"
git tag -a "v${version}" -m "panelkit v${version}"

echo "Tagged v${version}. Push with: git push --follow-tags"
