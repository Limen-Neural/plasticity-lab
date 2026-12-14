import io
import json
import os
import unittest
from unittest.mock import patch

import linear_pipeline as pipeline
import linear_release as preflight


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.planned = {
            **pipeline.TARGET,
            "stage": {"name": "Planned", "type": "planned"},
            "archivedAt": None,
            "completedAt": None,
        }
        self.records = [self.planned, {"version": None}, {"version": "0.3.0"}]
        self.data = {
            "releasePipelineByAccessKey": {"id": pipeline.PIPELINE_ID},
            "recentReleasesByAccessKey": self.records,
        }
        self.response = {"data": self.data}

    @patch.dict(os.environ, LINEAR_ACCESS_KEY="test-key")
    @patch("urllib.request.urlopen")
    def test_read_only_lookup_ignores_unrelated_releases(self, urlopen):
        urlopen.return_value = io.BytesIO(json.dumps(self.response).encode())
        pipeline.verify(pipeline.read_pipeline())
        urlopen.assert_called_once()
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.linear.app/graphql")
        self.assertEqual(request.get_header("Authorization"), "test-key")
        query = json.loads(request.data)["query"]
        self.assertTrue(query.strip().startswith("query "))
        self.assertNotIn("mutation", query)
        self.assertIn("includeArchived: true", query)

    @patch("linear_release.read_pipeline")
    def test_wrong_tag_or_candidate_stops_before_lookup(self, read_pipeline):
        with self.assertRaisesRegex(SystemExit, "Tag"):
            preflight.main("v0.3.0")
        manifest = b'[package]\nname = "plasticity-lab"\nversion = "0.3.0"'
        with patch("subprocess.check_output", side_effect=["a" * 40, manifest]):
            with self.assertRaisesRegex(SystemExit, "manifest"):
                preflight.main("v0.4.0")
        read_pipeline.assert_not_called()

    @patch("subprocess.check_output")
    def test_git_reads_only_candidate_checkout(self, git):
        manifest = b'[package]\nname = "plasticity-lab"\nversion = "0.4.0"'
        git.side_effect = ["a" * 40, manifest]
        self.assertEqual(preflight.candidate_sha(), "a" * 40)
        for call in git.call_args_list:
            self.assertEqual(call.kwargs["cwd"], "candidate")

    def test_missing_unversioned_or_ambiguous(self):
        for records in ([], [{"version": None}], [self.planned, {"version": "0.4.0"}]):
            with self.subTest(records=records), self.assertRaisesRegex(SystemExit, "Expected one"):
                self.records[:] = records
                pipeline.verify(self.response)

    def test_exact_identity_and_planned_stage(self):
        for change in (
            {"name": "New release"},
            {"id": "other"},
            {"url": self.planned["url"] + "-other"},
            {"stage": {"name": "Planned", "type": "started"}},
            {"stage": {"name": "In Progress", "type": "planned"}},
            {"archivedAt": "2026-12-01"},
            {"completedAt": "2026-12-01"},
        ):
            with self.subTest(change=change), self.assertRaises(SystemExit):
                self.records[0] = self.planned | change
                pipeline.verify(self.response)

    def test_wrong_pipeline(self):
        self.data["releasePipelineByAccessKey"]["id"] = "other"
        with self.assertRaisesRegex(SystemExit, "pipeline"):
            pipeline.verify(self.response)

    def test_partial_results(self):
        with self.assertRaisesRegex(SystemExit, "GraphQL"):
            pipeline.verify(self.response | {"errors": [{"message": "partial data"}]})
        self.records.extend([{"version": None}] * (pipeline.LIMIT - len(self.records)))
        with self.assertRaisesRegex(SystemExit, "full Linear page"):
            pipeline.verify(self.response)


if __name__ == "__main__":
    unittest.main()
