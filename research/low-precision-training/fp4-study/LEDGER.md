# Evidence ledger, 2026-12-01

Use git rev-parse HEAD to identify this checkout. The reviews name the immutable reviewed revision. No paid jobs were launched. Local execution used x86-64 CPU, Python 3.12.14, NumPy 2.3.5, PyTorch 2.11.0+cpu, Transformers 5.2.0. No CUDA device was exposed.

| Experiment | Outcome | Raw evidence |
|---|---|---|
| Three paired synthetic seeds, 512 generated prefixes each | Top conversion divergence lost to random and hard selection in all three seeds | runs/reference.json |
| Within target-loss-decile matched random and high-divergence selection | High divergence lost in all three seeds | runs/difficulty.json |
| Five synthetic update episodes, 3 seeds, 5 policies | Retention varied with replay policy; each key and episode retained | runs/reference.json |
| Qwen CPU, 8+8 prompts and 10 completion tokens, 2 updates | Dense won 3/3; the best sparse selector changed with the seed | runs/qwen{11,23,37}.json |
| Hardware smoke, 512-prompt confirmation, continual Qwen and matched-time runs | Pending a compatible GPU | native_pilot.py, local_update.py |

Reference JSON SHA-256 ff6ae18abfb34ce9640da3ae563787ed40830e439b3ec8f7110f6140c27cfd62. Synthetic results and matched difficulty controls are exploratory. Proposed primary native endpoint is unseen document-level next-token NLL after reloading the exported model. Lock a separate confirmation corpus, per-seed budget and meaningful margin before evaluating. Run native zero-adapter parity and one forward/backward shape trace first. Independently verify host and device allocations, tied weights, native operator identity and tolerance. The prior Granite SM121 benchmark is independent infrastructure evidence on another architecture and does not answer the selector question.

At the initial checkpoint, no final test had been opened. The subsequently locked CPU tests are described below. The native confirmation set remains unused. AI reviews are internal assessments only. Check the reviews directory in the delivered archive for the last evaluated paper revision.

## Revision after first mock review
The synthetic feature-overlap finding led to seen/unseen outcomes, 615-distinct-state comparators, and a preregistered nonoverlapping set of synthetic seeds. The second Deep Research audit motivated trimming versus hidden-feature diversity within identical difficulty bins. A prospective language-model test uses real WikiText articles and the same seven selectors within each seed. Both evidence/*protocol.md files were committed before generating their corresponding results. No result from these fresh experiments was used to retune a selector. Sources and both dated audit reports are linked in AUDIT.md.

The original synthetic logs, 5-episode input records and three Qwen smoke-test JSON logs reproduced byte for byte in a clean checkout. A clean CPU run also checks exact vs top-k-plus-tail replay storage and gradient flow. The external native backend, unlike the CPU reference, uses tile scales and quantizes activations. The two numerical settings must not be pooled.

Resource inventory: CPU execution only on this host. Each Qwen run uses 4 PyTorch threads; original study stores 494M frozen parameters in BF16 and FP32 adapter parameters. CPU elapsed time and process memory were not logged per arm, so these experiments cannot support measured efficiency claims. Independent native time/memory accounting and the teacher-free five-episode Qwen experiment remain open. External first- and second-pass Deep Research returned completed reports. Never infer an official ICML result from these internal assessments.
