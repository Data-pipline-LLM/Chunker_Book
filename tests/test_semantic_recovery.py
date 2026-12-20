import argparse
import uuid
import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from src import persian_ocr_chunker_full_llm_v14 as c
from api import main as api


class SemanticRecoveryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cfg = c.LLMConfig("http://mock/v1/chat/completions", "model",
                               cache_dir=self.root, cache_enabled=True)
        self.units = [
            c.AtomicUnit(f"u{i:06d}", i, "paragraph", "متن آزمایشی " * 10,
                         [c.LineRef(f"l{i}", i, 0, 1, "b", "Text", i, "متن آزمایشی " * 10)], [])
            for i in range(6)
        ]
        self.profile = c.BookProfile("section_prose", .9, 1, 6, 600, 600, 0, 0, 0, 0, 0, 0)
        self.policy = c.ChunkPolicy(10, 300, 3600, 5, 20, 1, 3, "test")
        self.args = argparse.Namespace(preset="sft_dpo_quality", strict_llm=True,
                          planner_max_input_tokens=3600, planner_max_units=3,
                          planner_text_limit=300, planner_overlap_units=0,
                          planner_adaptive_split_depth=4, planner_max_carry_units=8, planner_carry_keep_units=3, llm_concurrency=2)

    def test_final_tail_closed_without_losing_valid_interior_cut(self):
        plan = c.normalize_final_planner_plan({"end_uids": ["u000001"], "carry_start": "u000002"},
                                                 self.units[:3], True)
        self.assertEqual(plan["end_uids"], ["u000001", "u000002"])
        self.assertIsNone(plan["carry_start"])
        with self.assertRaises(ValueError):
            c.normalize_final_planner_plan({"end_uids": ["u999999"]}, self.units[:3], True)
        with self.assertRaises(ValueError):
            c.normalize_final_planner_plan({"end_uids": ["u000002", "u000001"]}, self.units[:3], True)

    def test_invalid_cached_response_corrected_and_only_valid_saved(self):
        def validate(obj):
            if obj.get("ok") != 1:
                raise ValueError("missing required result")
        seen = []
        def request(prompt, payload, cfg, max_tokens):
            seen.append(payload)
            return {"ok": 0} if len(seen) == 1 else {"ok": 1}
        with patch.object(c, "_request_llm_json", side_effect=request):
            self.assertEqual(c.call_llm_json("prompt", {}, self.cfg, validate=validate), {"ok": 1})
            self.assertEqual(c.call_llm_json("prompt", {}, self.cfg, validate=validate), {"ok": 1})
        self.assertEqual(len(seen), 2)
        self.assertIn("missing required result", seen[1]["validation_feedback"])
        cache = list(self.root.rglob("*.json"))
        self.assertEqual(len(cache), 1)
        self.assertEqual(json.loads(cache[0].read_text())["result"], {"ok": 1})
        cache[0].write_text('{"result":{"ok":0}}')
        with patch.object(c, "_request_llm_json", return_value={"ok": 1}) as fresh:
            self.assertEqual(c.call_llm_json("prompt", {}, self.cfg, validate=validate), {"ok": 1})
            fresh.assert_called_once()

    def test_persistent_bad_output_not_cached(self):
        def validate(obj):
            raise ValueError("bad range")
        with patch.object(c, "_request_llm_json", return_value={}) as request:
            with self.assertRaises(c.LLMOutputError):
                c.call_llm_json("prompt", {}, self.cfg, validate=validate)
        self.assertEqual(request.call_count, 2)
        self.assertFalse(list(self.root.rglob("*.json")))

    def test_transport_does_not_split_or_correct_planner_window(self):
        self.args.llm_concurrency = 1
        with patch.object(c, "_request_llm_json", side_effect=c.LLMTransientError("LLM_TRANSIENT_FAILURE")) as request:
            with self.assertRaises(c.LLMTransientError):
                c.llm_plan_chunks(self.units[:3], self.profile, self.policy, self.cfg, self.args, None)
        request.assert_called_once()

    def test_parallel_resume_only_failed_window(self):
        def first(prompt, payload, cfg, max_tokens):
            ids = [u["uid"] for u in payload["units"]]
            if ids[0] == "u000003":
                raise c.LLMTransientError("LLM_TRANSIENT_FAILURE")
            return {"end_uids": [ids[-1]], "carry_start": None}
        with patch.object(c, "_request_llm_json", side_effect=first):
            with self.assertRaises(c.LLMTransientError):
                c.llm_plan_chunks(self.units, self.profile, self.policy, self.cfg, self.args, None)
        self.assertEqual(len(list((self.root / "windows-v2").rglob("*.json"))), 1)
        seen = []
        def recovered(prompt, payload, cfg, max_tokens):
            ids = [u["uid"] for u in payload["units"]]
            seen.append(ids)
            return {"end_uids": [ids[-1]], "carry_start": None}
        with patch.object(c, "_request_llm_json", side_effect=recovered):
            groups = c.llm_plan_chunks(self.units, self.profile, self.policy, self.cfg, self.args, None)
        self.assertEqual(seen, [["u000003", "u000004", "u000005"]])
        c.assert_exact_group_coverage(groups, self.units)
        self.assertEqual(len(groups), 2)

    def test_planner_recovers_three_unit_error(self):
        self.args.llm_concurrency = 1
        with patch.object(c, "_request_llm_json", return_value={"end_uids": ["u000001"]}) as request:
            groups = c.llm_plan_chunks(self.units[:3], self.profile, self.policy, self.cfg, self.args, None)
        request.assert_called_once()
        c.assert_exact_group_coverage(groups, self.units[:3])
        self.assertEqual([[u.uid for u in g] for g in groups], [["u000000","u000001"],["u000002"]])

    def test_explicit_gap_gets_corrective_retry(self):
        self.args.llm_concurrency = 1
        replies = [
            {"chunks":[{"start":"u000001", "end":"u000002"}]},
            {"end_uids":["u000002"], "carry_start":None},
        ]
        with patch.object(c, "_request_llm_json", side_effect=replies) as request:
            groups = c.llm_plan_chunks(self.units[:3], self.profile, self.policy, self.cfg, self.args, None)
        self.assertEqual(request.call_count, 2)
        self.assertIn("validation_feedback", request.call_args.args[1])
        c.assert_exact_group_coverage(groups, self.units[:3])

    def test_atomizer_invalid_output_retried_before_cache(self):
        self.args.atomizer_max_input_tokens = 3600
        self.args.atomizer_max_lines = 20
        self.args.atomizer_text_limit = 300
        self.args.atomizer_adaptive_split_depth = 4
        self.args.atomizer_max_carry_lines = 8
        self.args.atomizer_carry_keep_lines = 3
        self.args.llm_concurrency = 1
        lines = [u.lines[0] for u in self.units]
        valid = {"atomic_units": [{"start_line": lines[0].lid, "end_line": lines[-1].lid,
                                    "unit_type":"paragraph"}], "carry_start_line": None}
        with patch.object(c, "_request_llm_json", side_effect=[{}, valid]) as request:
            atoms = c.llm_atomize(lines, self.profile, self.cfg, self.args, None)
        self.assertEqual(request.call_count, 2)
        self.assertEqual([line.lid for unit in atoms for line in unit.lines], [line.lid for line in lines])

    def test_atomizer_transport_not_split(self):
        self.args.atomizer_max_input_tokens = 3600
        self.args.atomizer_max_lines = 20
        self.args.atomizer_text_limit = 300
        self.args.atomizer_adaptive_split_depth = 4
        self.args.llm_concurrency = 1
        lines = [u.lines[0] for u in self.units]
        with patch.object(c, "_request_llm_json", side_effect=c.LLMTransientError("LLM_TRANSIENT_FAILURE")) as request:
            with self.assertRaises(c.LLMTransientError):
                c.llm_atomize(lines, self.profile, self.cfg, self.args, None)
        request.assert_called_once()

    def test_truncated_output_rejected_even_if_valid_json(self):
        import io
        response = {"choices": [{"finish_reason": "length", "message": {"content": '{"ok":1}'}}]}
        with patch.object(c.urllib.request, "urlopen", side_effect=lambda *a, **k: io.BytesIO(json.dumps(response).encode())) as request:
            with self.assertRaises(c.LLMOutputError):
                c.call_llm_json("prompt", {}, self.cfg)
        self.assertEqual(request.call_count, 2)
        self.assertFalse(list(self.root.rglob("*.json")))

    def test_non_context_400_is_not_retried(self):
        import io
        def fail(*a, **k):
            raise urllib.error.HTTPError(self.cfg.url, 400, "Bad Request", {}, io.BytesIO(b"invalid model configuration"))
        self.cfg.max_retries = 3
        with patch.object(c.urllib.request, "urlopen", side_effect=fail) as request:
            with self.assertRaises(c.LLMRequestError):
                c.call_llm_json("prompt", {}, self.cfg)
        request.assert_called_once()

    def test_http_502_classified_as_transient(self):
        self.cfg.max_retries = 3
        def fail(*args, **kwargs):
            raise urllib.error.HTTPError(self.cfg.url, 502, "Bad Gateway", {}, None)
        with patch.object(c.urllib.request, "urlopen", side_effect=fail) as request, patch.object(c.time, "sleep"):
            with self.assertRaises(c.LLMTransientError):
                c.call_llm_json("prompt", {}, self.cfg)
        self.assertEqual(request.call_count, 3)

    def test_api_requeue_and_fail_progress(self):
        with patch.object(api, "DATA_ROOT", self.root):
            jid = str(uuid.uuid4())
            path = api.paths_for(jid)["status"]
            api.atomic_write_json(path, {"job_id": jid, "status": "processing", "progress": 73,
                                         "transient_requeues": 0})
            with patch.object(api, "_schedule_transient_requeue") as schedule:
                self.assertTrue(api.requeue_transient_failure(jid, "LLM_TRANSIENT_FAILURE"))
                schedule.assert_called_once()
            status = api.read_status(jid)
            self.assertEqual(status["status"], "queued")
            self.assertEqual(status["progress"], 73)
            self.assertEqual(status["stage"], "retry_wait")
            api.fail_job(jid, "planning", "CHUNKER_FAILED", "failure")
            self.assertEqual(api.read_status(jid)["progress"], 73)

    def test_cache_inheritance_requires_same_input_and_failed_controlled_child(self):
        import uuid
        old, new = str(uuid.uuid4()), str(uuid.uuid4())
        with patch.object(api, "DATA_ROOT", self.root):
            oldpaths = api.paths_for(old)
            api.atomic_write_json(oldpaths["status"], {"controlled": True, "status": "failed",
                                                       "stage_mode":"full","input_sha256":"same"})
            cache = oldpaths["chunker_root"] / "_llm_cache" / "responses-v2" / "abc.json"
            cache.parent.mkdir(parents=True)
            cache.write_text("{}")
            self.assertFalse(api.inherit_semantic_cache(new, old, "different"))
            self.assertTrue(api.inherit_semantic_cache(new, old, "same"))
            self.assertTrue((api.paths_for(new)["chunker_root"] / "_llm_cache" / "responses-v2" / "abc.json").exists())


if __name__ == "__main__":
    unittest.main()
