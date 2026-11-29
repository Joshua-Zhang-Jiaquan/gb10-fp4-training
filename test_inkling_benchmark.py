"""Regression test for benchmark reuse across identical logits and changed implementations."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import numpy as np
import torch

from inkling_eval import benchmark_inference


class BenchmarkResume(TestCase):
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
