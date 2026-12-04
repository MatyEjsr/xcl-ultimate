# XCL Live Testing Queue (`testing-feed`)

Auto-generated every 5 minutes and on PR/check events by `.github/workflows/testing-feed.yml`.
Consume directly at:
`https://raw.githubusercontent.com/xcl-dev/xcl/testing-feed/queue.json`
(or uncached via GitHub API: `https://api.github.com/repos/xcl-dev/xcl/contents/queue.json?ref=testing-feed` with `Accept: application/vnd.github.raw+json`).

- `items`: open, non-draft, mergeable, CI-green, PR-check-green PRs on `main` still needing testing/merge-checks.
- `ready_to_merge`: gate-passing PRs with 2+ independent `safe to merge` checks on their current head, one of them on the card of each GPU vendor the PR targets (`gpu:*` label).
- `llm-cache.json`: per-commit (`<pr>:<head_sha>`) cache when optional `ANTHROPIC_API_KEY` triage is enabled.
- PRs disappear from `items` automatically when merged, closed, conflicted, draft, or ready to merge.
