import os
import unittest
from unittest.mock import patch

import complete_release as completion

SHA = "a" * 40
RELEASE_ID = completion.TARGET["id"]


@patch("complete_release.graphql")
class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.release = {
            **completion.TARGET,
            "commitSha": SHA,
            "stage": {"id": completion.RELEASED_STAGE, "type": "completed"},
        }
        self.result = {"success": True, "release": self.release}
        self.response = {"data": {"releaseUpdate": self.result}}

    @patch.dict(os.environ, LINEAR_RELEASE_UPDATE_KEY="test-key")
    def test_update_by_id_without_reassigning_version(self, graphql):
        graphql.return_value = self.response
        completion.complete(RELEASE_ID, SHA)
        graphql.assert_called_once_with("test-key", completion.UPDATE, {
            "id": RELEASE_ID,
            "input": {"stageId": completion.RELEASED_STAGE, "commitSha": SHA},
        })
        self.assertIn("releaseUpdate(id: $id, input: $input)", completion.UPDATE)

    @patch.dict(os.environ, LINEAR_RELEASE_UPDATE_KEY="test-key")
    def test_reject_unverified_inputs(self, graphql):
        for release_id, sha in (("other", SHA), (RELEASE_ID, "")):
            with self.subTest(release_id=release_id), self.assertRaises(SystemExit):
                completion.complete(release_id, sha)
        graphql.assert_not_called()

    @patch.dict(os.environ, LINEAR_RELEASE_UPDATE_KEY="")
    def test_no_version_fallback(self, graphql):
        with self.assertRaisesRegex(SystemExit, "LINEAR_RELEASE_UPDATE_KEY"):
            completion.complete(RELEASE_ID, SHA)
        graphql.assert_not_called()

    @patch.dict(os.environ, LINEAR_RELEASE_UPDATE_KEY="test-key")
    def test_reject_unconfirmed_completion(self, graphql):
        graphql.return_value = self.response
        for change in ({"id": "other"}, {"commitSha": "b" * 40}, {"stage": None}):
            self.result["release"] = self.release | change
            with self.subTest(change=change), self.assertRaises(SystemExit):
                completion.complete(RELEASE_ID, SHA)
