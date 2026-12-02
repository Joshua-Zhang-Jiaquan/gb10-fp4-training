# Which tokens help a low-precision model recover?

Research checkpoint. Read paper/main.pdf or build the paper from source. The first Deep Research audit and the issue-driven follow-up are linked in AUDIT.md. The measured tasks include held-out synthetic worlds, a keyed continual-learning task, and paired Qwen2.5-0.5B experiments on generated continuations and disjoint Wikipedia articles. The SM121 native Qwen trainer is a hardware-qualification candidate. No native Qwen measurement is included.

## Reproduce the measured results

Python 3.12, Linux x86-64. Create a new environment and run from the repository root. Downloads are needed once for Qwen. All training commands use local data and checkpoints. The CPU measurements used four PyTorch threads and one OpenBLAS thread.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install numpy==2.3.5
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
pip install transformers==5.2.0
export OPENBLAS_NUM_THREADS=1
python -m unittest discover -s tests -v
python reference.py --out runs/reference.json
python difficulty_control.py
python prepare_data.py --out evidence/episodes.json
hf download Qwen/Qwen2.5-0.5B --revision 060db6499f32faf8b98477b0a26969ef7d8b9987 --include '*.json' '*.safetensors' --local-dir /tmp/qwen-lowp
for seed in 11 23 37; do
  python qwen_reference.py --seed "$seed" --model /tmp/qwen-lowp --out "runs/qwen$seed.json"
done
python results.py
(cd paper && pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

The original NumPy run hash and numeric checks are recorded in LEDGER.md. The Qwen run files preserve the full selected-position set, generated ID sequences and per-prompt losses. Tolerance for same-environment re-execution is 1e-6 absolute KL, conditioned on identical sampled IDs. Changes in PyTorch CPU kernels or token sampling can produce different trajectories. The three Qwen seeds share the prompt set.

## Native qualification

The hardware code imports from a pinned external backend. Check that its test passes on the actual GPU before provisioning. CPU PyTorch cannot load this CUDA backend. Consult the pinned repository's results/environment.md for its validated host/compiler configuration. Keep its path on PYTHONPATH. Install pyarrow to prepare WikiText. Use files from the wikitext-103-raw-v1 configuration at revision b08601e04326c79dfdd32d625aee71d232d685c3. Preserve train* and validation* as distinct names.

```bash
git clone https://github.com/Joshua-Zhang-Jiaquan/gb10-fp4-training.git /tmp/sm121-lowp
git -C /tmp/sm121-lowp checkout 273ba96796d3e0c43424bb077ed4ca248331512a
(cd /tmp/sm121-lowp && bash build.sh)
export PYTHONPATH="/tmp/sm121-lowp:${PYTHONPATH:-}"
export NVFP4_BACKEND=warp
python prepare_data.py --wiki /path/to/wikitext-parquets --out /tmp/wiki-development.json
for arm in all random hard precision; do
  python native_pilot.py --model /tmp/qwen-lowp --data /tmp/wiki-development.json --arm "$arm" --seed 11 --out "/tmp/native-$arm"
done
HF_HUB_OFFLINE=1 python local_update.py --deployed /tmp/native-precision --episodes evidence/episodes.json --policy drift --general-data /tmp/wiki-development.json --out /tmp/local-drift
```

Repeat paired seeds 23 and 37. Compare the shared pool hashes. Use fresh directories and --budget-seconds for the end-to-end timed training comparison, deriving the common cap from independent development runs. The host-side cap is checked before starting an update, permitting up to one update's overshoot. Account separately for final evaluation/export and adjust budgets based on measured overhead before a matched-total-time claim. A profiler trace, actual held-out model reload and memory inventory on target hardware remain outstanding. None of the native command examples has been validated on this research host. Generated numerical facts in the five-episode stream are development evidence, separate from the real-world domain evaluation required for submission.

## Follow-up experiments

```bash
export OPENBLAS_NUM_THREADS=1
python coverage.py
python diversity.py
python confirm.py
pip install pyarrow==21.0.0
hf download Salesforce/wikitext --repo-type dataset --revision b08601e04326c79dfdd32d625aee71d232d685c3 --include 'wikitext-103-raw-v1/validation-*.parquet' --local-dir /tmp/lowp-wiki
wiki=$(find /tmp/lowp-wiki/wikitext-103-raw-v1 -name 'validation-*.parquet' -print -quit)
for seed in 11 23 37; do
  python document_test.py --seed "$seed" --model /tmp/qwen-lowp --wiki "$wiki" --out "runs/docs$seed.json"
done
python results.py
python second_results.py
(cd paper && pdflatex -halt-on-error main.tex && pdflatex -halt-on-error main.tex)
```

The exact dataset file SHA-256 is 204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c. Commit 3822172 froze the document protocol before evaluation and 9c0438b froze the new synthetic seed comparison before generating the new worlds. See AUDIT.md for both Deep Research reports.

For the full 512-prompt native pool, download wikitext-103-raw-v1/train-00000-of-00002.parquet and the validation parquet at the same revision into one directory, then run prepare_data.py --wiki as above. evidence/native-data-manifest.json contains every row hash and the full prepared-manifest digest. All 512 training articles differ from the validation article titles; prefixes were checked after tokenization. For compressed replay, set --cache-topk 32, retain the same --replay-bytes for every comparison, and run python check_replay.py to check tail pooling, byte counts and gradients independently on CPU. Exact replay uses --cache-topk 0.

For hardware qualification, collect a trace for a one-prompt run before scaling. A typical NVIDIA Nsight Systems command is below. Inspect the actual forward and backward launches for each representative shape. Verify the instruction-level FP4 operations from the compiled backend binary; traces are pending.
```bash
nsys profile --trace=cuda,nvtx -o /tmp/qwen-nvfp4-smoke python native_pilot.py --model /tmp/qwen-lowp --data /tmp/wiki-development.json --arm precision --limit 1 --length 10 --out /tmp/native-smoke
cuobjdump --dump-sass /tmp/sm121-lowp/build/libnvfp4.so > /tmp/nvfp4-assembly.txt
```
