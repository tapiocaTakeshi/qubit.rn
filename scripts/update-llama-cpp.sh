#!/bin/bash
#
# CI entry point of .github/workflows/sync-llama-cpp.yml: bump LLAMA_CPP_REF in
# vendor/VERSIONS to the latest commit of LLAMA_CPP_REPO (the qubit.cpp fork of
# llama.cpp; set LLAMA_CPP_BRANCH to follow a branch other than the default one), re-vendor with
# scripts/sync-vendor.sh, and commit the result on the current branch.
#
# The workflow owns the branch: it checks out auto/sync-llama.cpp (on top of
# the open sync PR, or fresh from main) before running this, and pushes after.
# When the vendor sync fails, whatever it produced is still committed so the
# branch can be pushed and fixed by hand; the script then exits non-zero.
set -euo pipefail

VERSIONS_FILE="vendor/VERSIONS"

# llama.cpp comes from the fork named by LLAMA_CPP_REPO (qubit.cpp), which has
# no bNNNNN releases: track the head of its default branch instead.
LLAMA_CPP_REPO=$(sed -n 's/^LLAMA_CPP_REPO=//p' "$VERSIONS_FILE")
LLAMA_CPP_BRANCH="${LLAMA_CPP_BRANCH:-HEAD}"

echo "🔍 Checking latest commit of $LLAMA_CPP_REPO ($LLAMA_CPP_BRANCH)..."
LATEST_TAG=$(git ls-remote "$LLAMA_CPP_REPO" "$LLAMA_CPP_BRANCH" | awk 'NR == 1 { print $1 }')

if [[ -z "$LATEST_TAG" ]]; then
  echo "❌ Failed to resolve the latest commit"
  exit 1
fi

CURRENT_TAG=$(sed -n 's/^LLAMA_CPP_REF=//p' "$VERSIONS_FILE")

echo "📌 Latest commit: $LATEST_TAG"
echo "📦 Current ref in $VERSIONS_FILE: $CURRENT_TAG"

commit_if_changed() {
  local message="$1"
  if git diff --quiet && git diff --cached --quiet && [[ -z "$(git ls-files --others --exclude-standard)" ]]; then
    echo "✅ No changes to commit"
    return
  fi
  echo "💾 Committing: $message"
  git add -A
  git commit -m "$message"
}

if [[ "$LATEST_TAG" == "$CURRENT_TAG" ]]; then
  echo "✅ Already at $LATEST_TAG"
  echo "🛠 Re-running the vendor sync to make sure vendor/ matches the pins..."
  COMMIT_MESSAGE="chore(sync): re-vendor qubit.cpp ${CURRENT_TAG:0:7} (no version change)"
else
  echo "📥 Updating qubit.cpp to $LATEST_TAG..."
  tmp=$(mktemp)
  sed "s/^LLAMA_CPP_REF=.*/LLAMA_CPP_REF=$LATEST_TAG/" "$VERSIONS_FILE" > "$tmp"
  mv "$tmp" "$VERSIONS_FILE"
  echo "🛠 Vendoring sources and applying patches..."
  COMMIT_MESSAGE="chore: update qubit.cpp to ${LATEST_TAG:0:7}"
fi

SYNC_STATUS=0
./scripts/sync-vendor.sh || SYNC_STATUS=$?

if [[ $SYNC_STATUS -ne 0 ]]; then
  echo "❌ Vendor sync failed (exit $SYNC_STATUS); committing the partial result so it can be fixed on the branch"
  commit_if_changed "$COMMIT_MESSAGE [sync failed, needs fixing]"
  exit $SYNC_STATUS
fi

commit_if_changed "$COMMIT_MESSAGE"
echo "🚀 Sync committed"
