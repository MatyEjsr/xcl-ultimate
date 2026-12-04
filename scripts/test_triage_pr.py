"""Unit tests for scripts/triage_pr.py."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))
import triage_pr as tp


class TestTriageClassification(unittest.TestCase):
    def test_docs_only_pr(self):
        files = ["AGENTS.md", "TESTING.md", ".github/workflows/stale.yml"]
        self.assertEqual(tp.classify_areas(files), ["area:docs-ci"])
        self.assertEqual(tp.classify_gpu_targets(files, "Docs: add PR testing guide"), [])
        self.assertEqual(tp.classify_test_tier(files, "Docs: add PR testing guide"), 0)

    def test_nvidia_wave32_recompiler_pr(self):
        files = ["crates/xcl/src/gpu/recomp/upper_lanes.rs", "crates/xcl/src/gpu/recomp/tests.rs"]
        areas = tp.classify_areas(files)
        self.assertIn("area:recompiler", areas)
        self.assertIn("area:tests", areas)
        self.assertEqual(
            tp.classify_gpu_targets(files, "Recompiler: fix split-wave64 upper lane mask on RTX 5090"),
            ["nvidia"],
        )
        self.assertEqual(tp.classify_test_tier(files, "Recompiler: fix split-wave64"), 1)

    def test_amd_wave64_d3d12_pr(self):
        files = ["crates/xcl/src/hle/d3d12x/device_x.rs"]
        self.assertEqual(tp.classify_areas(files), ["area:d3d12"])
        self.assertEqual(
            tp.classify_gpu_targets(files, "D3D12.X: RDNA4 native wave64 barrier hint"),
            ["amd"],
        )
        self.assertEqual(tp.classify_test_tier(files, "D3D12.X: RDNA4 native wave64 barrier hint"), 2)

    def test_shader_world_load_is_tier_3_both_gpus(self):
        files = ["crates/xcl/src/shaders/pipeline_library.rs", "crates/xcl/src/hle/d3d12x/vram.rs"]
        areas = tp.classify_areas(files)
        self.assertIn("area:shaders", areas)
        self.assertIn("area:memory", areas)
        self.assertEqual(tp.classify_gpu_targets(files, "Shaders: bounded startup pipeline library"), ["nvidia", "amd"])
        self.assertEqual(tp.classify_test_tier(files, "Shaders: bounded startup pipeline library"), 3)

    def test_non_gpu_hle_pr(self):
        files = ["crates/xcl/src/hle/dstorage.rs", "crates/xcl/src/vfs.rs"]
        body = (
            "Preserve queue order.\n\n"
            "**Tested**\n- AMD Ryzen 7 9800X3D, RTX 5090\n\n"
            "**Not tested**\n- AMD GPU\n"
        )
        self.assertEqual(tp.classify_areas(files), ["area:directstorage", "area:hle"])
        self.assertEqual(tp.classify_gpu_targets(files, "DirectStorage: preserve queue ordering", body), [])
        self.assertEqual(tp.classify_test_tier(files, "DirectStorage: preserve queue ordering"), 1)


class TestMergeCheckParsing(unittest.TestCase):
    def test_parses_linked_sha_and_deduplicates_and_excludes_author(self):
        head = "d338db7a8e24aeb0f42c4c96d98bacd651550f29"
        comments = [
            {
                "author": "pr_author",
                "body": f"merge-check\nhead: {head}\nverdict: safe to merge\nhardware / tool: RTX 5090",
            },
            {
                "author": "hollow",
                "body": f"merge-check\nhead: [`d338db7`](https://example.com)\nverdict: not yet: missing test\nhardware / tool: RTX 5070 Ti",
            },
            {
                "author": "hollow",
                "body": f"merge-check\nhead: [`d338db7`](https://example.com)\nverdict: safe to merge\nhardware / tool: AMD Ryzen 7 9800X3D, RTX 5070 Ti",
            },
            {
                "author": "throny",
                "body": f"merge-check\nhead: {head[:12]}\nverdict: safe to merge\nhardware / tool: RX 9070 XT (RDNA4)",
            },
            {
                "author": "stale_checker",
                "body": "merge-check\nhead: 000000000000\nverdict: safe to merge",
            },
        ]
        mc = tp.parse_merge_checks(comments, "pr_author", head)
        self.assertEqual(mc["safe_count"], 2)
        self.assertEqual(mc["not_yet_count"], 0)
        self.assertEqual(mc["safe_users"], ["hollow", "throny"])
        self.assertTrue(mc["tested_nvidia"])
        self.assertTrue(mc["tested_amd"])

    def test_card_a_check_ran_on(self):
        head = "d338db7a8e24aeb0f42c4c96d98bacd651550f29"

        def vendors(hw):
            body = f"merge-check\nhead: {head}\nverdict: safe to merge\nhardware / tool: {hw}"
            mc = tp.parse_merge_checks([{"author": "a", "body": body}], "pr_author", head)
            return {v for v in ("nvidia", "amd") if mc[f"tested_{v}"]}

        # examples from the review of #3709
        self.assertEqual(vendors("RTX 4090 (not tested on AMD)"), {"nvidia"})
        self.assertEqual(vendors("RTX 5070 Ti, AMD 9800X3D, Windows 11"), {"nvidia"})
        self.assertEqual(vendors("RTX 5070 Ti, AMD Ryzen 7 9800X3D"), {"nvidia"})
        self.assertEqual(vendors("RTX 4080, wave64 split in halves"), {"nvidia"})
        self.assertEqual(vendors("RTX5070 Ti"), {"nvidia"})
        self.assertEqual(vendors("GTX1080"), {"nvidia"})
        self.assertEqual(vendors("NVIDIA GeForce RTX 4080"), {"nvidia"})
        self.assertEqual(vendors("RX 9070 XT (RDNA4)"), {"amd"})
        self.assertEqual(vendors("Radeon 780M iGPU"), {"amd"})
        self.assertEqual(vendors("AMD 7900 XTX"), {"amd"})
        self.assertEqual(vendors("RTX 4080 + RX 6800"), {"nvidia", "amd"})
        self.assertEqual(vendors("Intel Arc A770"), set())

    def test_amd_only_pr_needs_only_an_amd_check(self):
        mc = {"safe_count": 2, "not_yet_count": 0, "tested_nvidia": True, "tested_amd": False, "title_run": True}
        labels = tp.compute_managed_labels(
            files=["crates/xcl/src/gpu/recomp/lower.rs"], title="Recompiler: native wave64 on RDNA", body="",
            existing_labels=set(), is_draft=False, is_conflicting=False,
            ci_state="SUCCESS", pr_check_state="SUCCESS", merge_checks=mc)
        self.assertIn("gpu:amd", labels)
        self.assertIn("needs:amd-test", labels)
        self.assertNotIn("needs:nvidia-test", labels)
        self.assertNotIn("ready-to-merge", labels)

    def test_managed_labels_needs_2nd_check_and_amd_needed(self):
        mc = {
            "safe_count": 1,
            "not_yet_count": 0,
            "tested_nvidia": True,
            "tested_amd": False,
        }
        labels = tp.compute_managed_labels(
            files=["crates/xcl/src/hle/d3d12x/sparse.rs"],
            title="D3D12.X: sparse tile mapping",
            body="",
            existing_labels={"goal:world-load"},
            is_draft=False,
            is_conflicting=False,
            ci_state="SUCCESS",
            pr_check_state="SUCCESS",
            merge_checks=mc,
        )
        self.assertIn("area:d3d12", labels)
        self.assertIn("area:memory", labels)
        self.assertIn("gpu:both", labels)
        self.assertIn("needs-2nd-check", labels)
        self.assertIn("needs:amd-test", labels)
        self.assertNotIn("needs:nvidia-test", labels)
        self.assertNotIn("ready-to-merge", labels)

    def _labels_for_gates(self, ci_state, pr_check_state, existing):
        mc = {"safe_count": 1, "not_yet_count": 0, "tested_nvidia": True, "tested_amd": False}
        return tp.compute_managed_labels(
            files=["crates/xcl/src/hle/d3d12x/sparse.rs"],
            title="D3D12.X: sparse tile mapping",
            body="",
            existing_labels=existing,
            is_draft=False,
            is_conflicting=False,
            ci_state=ci_state,
            pr_check_state=pr_check_state,
            merge_checks=mc,
        )

    def test_pending_pr_check_keeps_merge_check_labels(self):
        # A body edit restarts the PR description check (seen on #3038).
        labels = self._labels_for_gates("SUCCESS", "IN_PROGRESS", {"needs-2nd-check", "needs:amd-test"})
        self.assertIn("needs-2nd-check", labels)
        self.assertIn("needs:amd-test", labels)

    def test_pending_gates_add_no_merge_check_labels(self):
        labels = self._labels_for_gates("IN_PROGRESS", "QUEUED", set())
        self.assertNotIn("needs-2nd-check", labels)
        self.assertNotIn("needs:amd-test", labels)

    def test_pending_gates_drop_labels_the_checks_no_longer_support(self):
        labels = self._labels_for_gates("SUCCESS", "IN_PROGRESS", {"ready-to-merge"})
        self.assertNotIn("ready-to-merge", labels)

    def test_failed_gate_still_removes_merge_check_labels(self):
        labels = self._labels_for_gates("FAILURE", "IN_PROGRESS", {"needs-2nd-check", "needs:amd-test"})
        self.assertNotIn("needs-2nd-check", labels)
        self.assertNotIn("needs:amd-test", labels)

    def _both_gpus_with_two_safe_checks(self, tested_amd, title_run=True, files=None):
        mc = {"safe_count": 2, "not_yet_count": 0, "tested_nvidia": True, "tested_amd": tested_amd,
              "title_run": title_run}
        return tp.compute_managed_labels(
            files=files or ["crates/xcl/src/hle/d3d12x/sparse.rs"],
            title="D3D12.X: sparse tile mapping",
            body="",
            existing_labels=set(),
            is_draft=False,
            is_conflicting=False,
            ci_state="SUCCESS",
            pr_check_state="SUCCESS",
            merge_checks=mc,
        )

    def test_two_safe_checks_on_nvidia_only_still_need_an_amd_test(self):
        labels = self._both_gpus_with_two_safe_checks(tested_amd=False)
        self.assertIn("gpu:both", labels)
        self.assertIn("needs:amd-test", labels)
        self.assertNotIn("ready-to-merge", labels)

    def test_unchecked_pr_gets_no_vendor_label(self):
        # needs:*-test keep a PR from going stale, so they wait for a first safe check (review of #3709)
        mc = {"safe_count": 0, "not_yet_count": 0, "tested_nvidia": False, "tested_amd": False}
        labels = tp.compute_managed_labels(
            files=["crates/xcl/src/hle/d3d12x/sparse.rs"], title="D3D12.X: sparse tile mapping", body="",
            existing_labels=set(), is_draft=False, is_conflicting=False,
            ci_state="SUCCESS", pr_check_state="SUCCESS", merge_checks=mc)
        self.assertIn("needs-1st-check", labels)
        self.assertNotIn("needs:amd-test", labels)
        self.assertNotIn("needs:nvidia-test", labels)

    def test_two_safe_checks_on_both_vendors_are_ready(self):
        labels = self._both_gpus_with_two_safe_checks(tested_amd=True)
        self.assertIn("ready-to-merge", labels)
        self.assertNotIn("needs:amd-test", labels)
        self.assertNotIn("needs:nvidia-test", labels)
        self.assertNotIn("needs:title-run", labels)

    def test_runtime_change_without_a_title_run_is_not_ready(self):
        labels = self._both_gpus_with_two_safe_checks(tested_amd=True, title_run=False)
        self.assertIn("needs:title-run", labels)
        self.assertNotIn("ready-to-merge", labels)

    def test_test_only_change_needs_no_title_run(self):
        labels = self._both_gpus_with_two_safe_checks(
            tested_amd=True, title_run=False, files=["crates/xcl/tests/frame_clock.rs"])
        self.assertNotIn("needs:title-run", labels)

    def test_test_only_label_needs_no_title_run(self):
        mc = {"safe_count": 2, "not_yet_count": 0, "tested_nvidia": True, "tested_amd": True, "title_run": False}
        labels = tp.compute_managed_labels(
            files=["crates/xcl/src/hle/d3d12x/sparse.rs"], title="D3D12.X: sparse tile mapping", body="",
            existing_labels={"test-only"}, is_draft=False, is_conflicting=False,
            ci_state="SUCCESS", pr_check_state="SUCCESS", merge_checks=mc)
        self.assertNotIn("needs:title-run", labels)
        self.assertIn("ready-to-merge", labels)

    def test_parses_title_run_lines(self):
        head = "d338db7a8e24aeb0f42c4c96d98bacd651550f29"

        def check(line):
            body = f"merge-check\nhead: {head}\n{line}\nverdict: safe to merge\nhardware / tool: RTX 4080"
            return tp.parse_merge_checks([{"author": "a", "body": body}], "pr_author", head)["title_run"]

        self.assertTrue(check("title run: retail title, RTX 4080, 300 s in the world, 0 removals, 0 crashes"))
        self.assertFalse(check("title run: none"))
        self.assertFalse(check("title run: <for a change to crates/xcl/src outside tests: ...>"))
        self.assertFalse(check("review: read the whole diff"))
        # review of #3709: only a positive form with the time in the world counts
        self.assertTrue(check("title run: retail title, 15 min in the world, no crash, no device removal, 3.1 presents/s"))
        self.assertFalse(check("title run: not run"))
        self.assertFalse(check("title run: skipped (no GPU)"))
        self.assertFalse(check("title run: no"))
        self.assertFalse(check("title run: did not reach the world in 300 s"))
        self.assertFalse(check("title run: n/a"))
        self.assertFalse(check("title run: retail title reached the world"))  # no time in the world

    def test_managed_labels_conflict_and_failed_pr_check(self):
        mc = {"safe_count": 0, "not_yet_count": 0, "tested_nvidia": False, "tested_amd": False}
        labels = tp.compute_managed_labels(
            files=["crates/xcl/src/hle/d3d12x/sparse.rs"],
            title="D3D12.X: sparse tile mapping",
            body="",
            existing_labels=set(),
            is_draft=False,
            is_conflicting=True,
            ci_state="SUCCESS",
            pr_check_state="FAILURE",
            merge_checks=mc,
        )
        self.assertIn("needs-rebase", labels)
        self.assertIn("needs-pr-check", labels)
        self.assertNotIn("needs-1st-check", labels)
        self.assertNotIn("needs:nvidia-test", labels)


class TestLlmTriageValidation(unittest.TestCase):
    def test_parses_fenced_json_and_normalizes(self):
        raw = """```json
        {
          "gpu_targets": ["AMD", "invalid", "nvidia"],
          "test_tier": 9,
          "testing_hint": "  Verify sparse tile bounds   and smoke run.  ",
          "red_flags": ["Touches sparse allocator without edge test", "a", "b", "c"]
        }
        ```"""
        out = tp.validate_llm_triage(raw)
        self.assertIsNotNone(out)
        self.assertEqual(out["gpu_targets"], ["nvidia", "amd"])
        self.assertEqual(out["test_tier"], 3)
        self.assertEqual(out["testing_hint"], "Verify sparse tile bounds and smoke run.")
        self.assertEqual(len(out["red_flags"]), 3)

    def test_rejects_malformed_or_boolean_tier(self):
        self.assertIsNone(tp.validate_llm_triage("not json at all"))
        self.assertIsNone(
            tp.validate_llm_triage('{"gpu_targets": [], "test_tier": true, "testing_hint": "ok"}')
        )
        self.assertIsNone(
            tp.validate_llm_triage('{"gpu_targets": [], "test_tier": 1, "testing_hint": ""}')
        )


class FakeSearchClient:
    def __init__(self, hits, pulls, commit_pulls=(), lag=0, hits_later=()):
        self.hits = hits
        self.pulls = pulls
        self.commit_pulls = list(commit_pulls)
        self.lag = lag
        self.hits_later = list(hits_later)
        self.searches = 0
        self.paths = []

    def rest(self, method, path, data=None):
        self.paths.append(path)
        if path.startswith("search/issues"):
            self.searches += 1
            hits = self.hits_later if self.searches > self.lag and self.hits_later else self.hits
            return {"items": [{"number": n} for n in hits]}
        if path.endswith("/pulls") and "/commits/" in path:
            return [{"number": n} for n in self.commit_pulls]
        return self.pulls[int(path.rsplit("/", 1)[1])]


class TestFindOpenPrsForSha(unittest.TestCase):
    SHA = "a" * 40

    def find(self, gh):
        self.sleeps = []
        return tp.find_open_prs_for_sha(gh, "xcl-dev/xcl", self.SHA, sleep=self.sleeps.append)

    def test_fork_pr_found_by_search(self):
        gh = FakeSearchClient([3686], {3686: {"state": "open", "head": {"sha": self.SHA}}})
        self.assertEqual(self.find(gh), [3686])
        self.assertIn(self.SHA, gh.paths[0])
        self.assertEqual(self.sleeps, [])

    def test_no_match_retries_three_searches_then_returns_empty(self):
        gh = FakeSearchClient([], {})
        self.assertEqual(self.find(gh), [])
        self.assertEqual(sum(p.startswith("search/") for p in gh.paths), 3)
        self.assertEqual(self.sleeps, [10.0, 10.0])

    def test_search_lag_found_on_retry(self):
        gh = FakeSearchClient([], {7: {"state": "open", "head": {"sha": self.SHA}}}, lag=1, hits_later=[7])
        self.assertEqual(self.find(gh), [7])
        self.assertEqual(self.sleeps, [10.0])

    def test_same_repo_pr_found_by_commit_pulls(self):
        gh = FakeSearchClient([], {5: {"state": "open", "head": {"sha": self.SHA}}}, commit_pulls=[5])
        self.assertEqual(self.find(gh), [5])

    def test_several_open_prs_and_stale_hits(self):
        gh = FakeSearchClient(
            [12, 10, 11],
            {
                10: {"state": "open", "head": {"sha": self.SHA}},
                11: {"state": "open", "head": {"sha": "b" * 40}},
                12: {"state": "open", "head": {"sha": self.SHA}},
            },
            commit_pulls=[12],
        )
        self.assertEqual(self.find(gh), [10, 12])

    def test_malformed_sha_makes_no_request(self):
        gh = FakeSearchClient([1], {})
        self.assertEqual(tp.find_open_prs_for_sha(gh, "xcl-dev/xcl", "abc+is:closed"), [])
        self.assertEqual(gh.paths, [])


if __name__ == "__main__":
    unittest.main()
