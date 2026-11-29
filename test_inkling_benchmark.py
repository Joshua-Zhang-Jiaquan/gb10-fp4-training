"""Regression test for benchmark reuse across identical logits and changed implementations."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch

from inkling_eval import benchmark_inference
from inkling_model import save_packed
from inkling_timings import replay_checks


class BenchmarkResume(TestCase):
    def test_pipelined_save_propagates_writer_failure(self):
        model = torch.nn.Module()
        model.first = torch.nn.Linear(8, 8)
        model.second = torch.nn.Linear(8, 8)
        metadata = SimpleNamespace(save_pretrained=lambda _: None)
        model.config = metadata
        original = torch.save

        def inject(state, path):
            if path.name == "second.pt":
                raise OSError("injected shard failure")
            return original(state, path)

        with (
            TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"INKLING_PIPELINED_SAVE": "1"}),
            patch(
                "inkling_model.checkpoint_groups",
                return_value=(("first", model.first), ("second", model.second)),
            ),
        ):
            root = Path(tmp)
            dest = root / "packed"
            with (
                patch("torch.save", side_effect=inject),
                self.assertRaisesRegex(OSError, "injected"),
            ):
                save_packed(model, {}, metadata, dest)
            self.assertEqual(list(root.iterdir()), [])
            save_packed(model, {}, metadata, dest)
            with self.assertRaises(FileExistsError):
                save_packed(model, {}, metadata, dest)
            for name, child in model.named_children():
                state = torch.load(dest / f"{name}.pt", weights_only=True)
                torch.testing.assert_close(state, child.state_dict(), rtol=0, atol=0)

    def test_replay_compares_losses_and_document_identity(self):
        with TemporaryDirectory() as tmp:
            folders = [Path(tmp) / name for name in ("before", "after")]
            dev = {
                "split": "dev",
                "documents": [{"doc": 4, "n": 8, "nll_sum": 12.0}],
                "nats_per_target": 1.5,
                "prompts": [],
                "sample_sha256": "a",
            }
            for i, folder in enumerate(folders):
                (folder / "live").mkdir(parents=True)
                (folder / "updates.jsonl").write_text(
                    json.dumps({"stage": "update", "step": 1, "loss": 2.0 + i})
                )
                (folder / "bench-state.json").write_text(
                    json.dumps(
                        {
                            "parameter_and_optimizer_sha256": str(i),
                            "cuda_rng_sha256": "same",
                        }
                    )
                )
                (folder / "live/dev.json").write_text(json.dumps(dev))
            checks = replay_checks(*folders)
            self.assertEqual(checks["first_different_update_loss"], 1)
            self.assertFalse(checks["adapters_and_optimizer_equal"])
            self.assertTrue(checks["document_losses_equal"])
            dev["documents"][0]["doc"] = 5
            (folders[1] / "live/dev.json").write_text(json.dumps(dev))
            with self.assertRaisesRegex(ValueError, "documents"):
                replay_checks(*folders)

    def test_kernel_change_invalidates_truncated_run(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            np.save(path / "dev.npy", np.zeros((2, 513), dtype=np.int32))
            model = torch.nn.Identity()
            real_tensor = torch.tensor

            def run(backend):
                benchmark_inference(model, path, path, 2, "unchanged-logits", backend)

            with (
                patch(
                    "torch.tensor",
                    side_effect=lambda v, **kw: real_tensor(v, dtype=kw["dtype"]),
                ),
                patch("torch.cuda.get_device_name", return_value="test GPU"),
                patch("torch.cuda.reset_peak_memory_stats"),
                patch("torch.cuda.max_memory_allocated", return_value=0),
                patch("torch.cuda.empty_cache"),
                patch("inkling_eval.generation_trial") as generate,
            ):

                def trial(_, prompts, tokens):
                    return {
                        "batch": prompts.size(0),
                        "prompt_tokens": prompts.size(1),
                        "new_tokens_per_sequence": tokens,
                    }

                generate.side_effect = trial
                run("reference-a")
                self.assertEqual(
                    len(json.loads((path / "inference.json").read_text())), 8
                )
                generate.reset_mock()
                run("reference-a")
                generate.assert_not_called()
                generate.side_effect = RuntimeError("interrupted after identity update")
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    run("reference-b")
                self.assertEqual(json.loads((path / "inference.json").read_text()), [])
                generate.side_effect = trial
                run("reference-b")
                self.assertEqual(
                    len(json.loads((path / "inference.json").read_text())), 8
                )
                ids = np.load(path / "dev.npy")
                ids[1, 100] += 1
                np.save(path / "dev.npy", ids)
                generate.reset_mock()
                run("reference-b")
                self.assertEqual(generate.call_count, 12)


if __name__ == "__main__":
    main()
