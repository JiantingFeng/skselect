#!/usr/bin/env bash
# Mirror the website and its Markdown pages without rewriting branch history.
set -euo pipefail
site=$(cd "$1" && pwd)
test -f "$site/index.html"
test -f "$site/llms-full.txt"
test -f "$site/index.md"
test -n "$GITHUB_SHA"

current=$(git ls-remote origin refs/heads/main | cut -f1)
if [[ "$current" != "$GITHUB_SHA" ]]; then
  echo "A newer main commit is available. Skipping this deployment."
  if [[ -n "${GITHUB_OUTPUT:-}" ]]; then echo "outdated=true" >> "$GITHUB_OUTPUT"; fi
  exit 0
fi

cp "$site/index.md" "$site/README.md"
printf '\n## Documentation\n\n' >> "$site/README.md"
printf '[Interactive site](https://jiantingfeng.github.io/skselect/) · [Quickstart](quickstart.md) · [Gain comparison](gain_comparison.md) · [Real data](real_data.md) · [Methods](methods.md) · [API](api_reference.md) · [Benchmarks](benchmarks.md) · [References](references.md) · [For agents](agents.md)\n' >> "$site/README.md"
printf '%s\n' "$GITHUB_SHA" > "$site/source-revision.txt"

parent=()
if git ls-remote --exit-code --heads origin docs > /dev/null; then
  git fetch --no-tags --depth=1 origin refs/heads/docs
  parent=(-p "$(git rev-parse FETCH_HEAD)")
fi

repo=$(git rev-parse --absolute-git-dir)
export GIT_INDEX_FILE="$RUNNER_TEMP/skselect-docs.index"
export GIT_AUTHOR_NAME="github-actions[bot]"
export GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com"
export GIT_COMMITTER_NAME="$GIT_AUTHOR_NAME" GIT_COMMITTER_EMAIL="$GIT_AUTHOR_EMAIL"
tree=$(
  cd "$site"
  export GIT_DIR="$repo" GIT_WORK_TREE="$site"
  git read-tree --empty
  git add -f --all .
  git write-tree
)
commit=$(git commit-tree "$tree" "${parent[@]}" -m "Docs for $GITHUB_SHA")
git push origin "$commit:refs/heads/docs"
