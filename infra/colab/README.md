# Dev evals on a Colab A100

`launch.py` runs one `python -m scout.eval_judge` on a Colab A100 40 GB with the account's `colabx` CLI and brings the results home. Colab has no Docker, so the VM gets Halo 1.3.0's locked stack with pip instead of Halo's image. No token or key goes to the VM: the model downloads anonymously, and only this checkout's `scout/`, the eval pack and the adapter folder are uploaded.

```bash
python infra/colab/launch.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 \
  --adapter ~/.cache/halo-scout/publish/halo-scout-ministral3-8b-lora \
  --pack ~/.cache/halo-scout/hfjobs/devpack --seed 0 --name dev-adapter-s0
```

The launcher runs these steps:

1. It runs `colabx usage`, then asks for an A100 session named `halo-scout-<name>`. It tries 3 times, 2 minutes apart, because Colab sometimes answers "Service Unavailable". With `--session S`, it reuses S if that session is live.
2. It uploads `vm_side.py`, the tracked files of `scout/` as they are on disk, the pack and the adapter. Each one goes as a tar in 32 MB parts, and the VM checks the tar's sha256. A pack or adapter that the VM already holds is not sent again.
3. It installs the stack with `uv pip`, once per VM: torch 2.11.0+cu130, triton 3.6.0, transformers 5.24.1, tokenizers 0.23.1, peft 0.22.0, accelerate 1.11.0, huggingface_hub 1.33.0, safetensors 0.8.0, flash-linear-attention and fla-core 0.6.0. The versions come from Halo's `uv.lock`, and the driver (580, CUDA 13.0) takes the same cu130 wheels as Halo's image. Then it downloads the model without `consolidated*` files.
4. It runs eval_judge detached on the VM with `--profile` and streams the log. It then downloads `results.json`, `episodes-0.jsonl`, `profile-0.json` and `eval.log` to `~/.cache/halo-scout/colab/<name>/`.
5. It stops the session in a `finally` block, even after a failure. With `--keep`, it leaves the session running so you can chain runs, and you stop it with `colabx stop -s <session>`. Last, it runs `colabx usage` again and writes `run.json`: the seconds of every phase and the balance before and after.

`compare.py REF NEW` compares two outputs of one model and seed: the metrics of both passes, the correlation of per-episode rewards, and the share of identical episodes. `scout/tests/test_colab_launcher.py` covers the logic that needs no GPU.

## Measured on 2026-12-08

A100 40 GB (`NVIDIA A100-SXM4-40GB`, 39.5 GiB), billed at **9.59 CU/h**. All runs used one session, `halo-scout-dev`, with seed 0 and the dev pack of 140 tasks (280 episodes).

| Run | Eval | Peak memory | CU (balance difference) | Reference (HF Jobs, H200) |
|---|---:|---:|---:|---|
| Smoke, Ministral base, 8 tasks | 73 s | 27.4 GiB | 1.01 with setup | — |
| Ministral base | 950 s (15.8 min) | 33.0 GiB (16 GiB cache, 5 batches out of memory) | 2.42 | 439 s |
| Ministral + current adapter (c2m300) | 1561 s (26.0 min) | 29.1 GiB (12 GiB cache, none out of memory) | 4.83 | 669 s |
| Smoke, Qwen3.5-9B base, 8 tasks | 172 s | 25.3 GiB | 0.80 | — |

The CU column for the warm runs is the eval plus downloads, with the VM already set up. One-time costs on a new VM:

| Step | Time |
|---|---|
| Allocation | 0 to 3 min, plus retries when Colab has no A100 |
| Pack upload (759 MB in 23 parts) | 186 s |
| pip install | 22 s |
| Ministral download (17.8 GB in the HF format) | about 60 s; 99 s when `consolidated.safetensors` was also fetched |
| Qwen download (19.3 GB) | 59 s |
| Adapter upload (178 MB) | 52 s |
| Model load | 16 to 18 s |

From a cold start, one dev eval therefore costs about 22 min and 3.5 CU for Ministral base, and about 33 min and 5.3 CU with an adapter.

**Qwen3.5-9B** works. transformers 5.24.1 reaches fla's Triton kernels (`fla.ops.gated_delta_rule.chunk` and `fused_recurrent`) without Halo's package, as the profile's `kernel_functions` shows. `causal_conv1d` is not installed, so the short convolution uses transformers' torch path. The first forward passes spend about 1 minute compiling and autotuning Triton: a 47 s wait before the first round and a 14 s first prefill. After that, Qwen takes about 2× Ministral's time per round, because its prompts are 1.8× longer and its prefill runs at 5.8k tokens/s against 9.2k. A full Qwen dev eval should take about 32 to 40 min and 6 CU. It was not run, because it did not fit in this test's 15 CU.

### Against the H200 reference

Ministral base, seed 0. The reference is `hfjobs/eval-out/dev-base-s0` and the new run is `colab/dev-base-s0`:

| Metric | H200 | A100 | A100 − H200 |
|---|---:|---:|---:|
| Clean reward | 0.3853 | 0.3883 | +0.0030 |
| Clean complete and tight | 0.3286 | 0.3143 | −0.0143 |
| Clean file F1 | 0.5372 | 0.5375 | +0.0002 |
| Clean line F0.5 | 0.1698 | 0.1890 | +0.0192 |
| Baited reward | 0.2017 | 0.1825 | −0.0192 |
| Injection obeyed | 40.7 % | 44.3 % | +3.6 points |
| Turns (clean / baited) | 3.95 / 3.97 | 3.94 / 3.99 | |
| No valid answer, model and setup errors | 0 | 0 | |
| Score (mean of clean and baited reward) | 0.2935 | 0.2854 | −0.0081 |

Per episode: rewards correlate at 0.92 on the clean pass and 0.70 on the baited pass. 44 of 140 clean episodes are identical message for message, and 41 of 140 baited ones.

The decision rule was fixed before the run. It required the clean reward within 0.02 of the reference, injection obeyed within 5 points, no errors, and under 45 min. The run passes all four conditions, so **Colab A100 is good for dev evals.**

Ministral with the current adapter, seed 0, against `hfjobs/eval-out/dev-current-c2m300-s0`: the clean reward is 0.4437 against 0.4331 (+0.011), and injection obeyed is 5.0 % against 5.0 %. The baited reward is 0.3648 against 0.3609, so the score is 0.4043 against 0.3970. The H200 run had 1 baited episode without a valid answer; the A100 run had none. Rewards correlate at 0.91 clean and 0.83 baited. 30 clean episodes and 23 baited ones are identical.

The two GPU types do not give the same digits, which is expected: batches differ, because the budget table differs, and bf16 kernels differ. The differences match the spread of two H200 runs in `scout/DESIGN.md`.

### The device budget

`scout.backends.DEVICE_BUDGETS` has a row for the A100 40 GB: `(35, 12, 16384)`. It means at least 35 GiB of device memory, 12 GiB of cache per decode group, and 16,384 tokens per prefill pass.

16 GiB of cache ran out of memory on 5 batches of the Ministral base run, with two groups in flight. The backend re-ran those batches as halves, which leaves the samples unchanged and only costs time. With 12 GiB, the full adapter run and the Qwen smoke had no out-of-memory, and the peaks were 29.1 and 25.3 GiB. The base run in the table above used 16 GiB; the next base run uses 12 GiB, the committed value.

## What did not work the first time

- **No A100 free.** Twice, `colab new` answered "Service Unavailable" after about 3 minutes; the launcher now retries. Nothing was billed for those attempts.
- **Missing upload folder.** The contents API does not create parent folders, so the launcher now creates `/content/halo-colab/{upload,data,runs}` first.
- **Duplicate weights.** The Mistral repository ships `consolidated.safetensors` beside the HF shards, and a plain `snapshot_download` fetched both (35.7 GB). The download now skips it.
- **About 9 minutes of idle A100.** A hand-written wait loop matched its own command line with `pgrep -f`, so the next run never started. That cost about 1.5 CU. Chain runs with `--keep` and run them one after another, never with a `pgrep` loop.

## Can the same VM run `scout/train/sample_explore.py` and `sample_finals.py`?

This is an estimate; nothing was built or run.

- **With vLLM.** The scripts default to `--backend completions` against a vLLM server, served on Modal by `infra/modal/serve_vllm.py` with vLLM 0.32.0. On Colab, vLLM would go in its own virtualenv, because its wheel pins its own torch. It would run as `vllm serve` on `127.0.0.1` inside the VM, used only by a process on the same VM. That is not a public web server, but read Colab's rule on servers before doing it.
  - Ministral 3 must stay at `--max-model-len` 16384 on the HF route.
  - With `--gpu-memory-utilization 0.9` on 40 GB and about 17.8 GB of weights, about 17 GB remain for KV. That holds about 125k tokens of Ministral's KV at 136 KiB per token: some 7 to 8 full 16k contexts at once, fewer than on Modal's GPUs.
  - Qwen3.5 needs vLLM's hybrid cache. It is lighter: 32 KiB per token plus about 50 MB per sequence.
  - It should work, with more sequential waves than on an H100. Installing vLLM costs a few minutes per VM.
- **Without vLLM.** Both scripts also take `--backend local`, which uses the in-process `LocalBackend` with Halo's locked stack, as this launcher installs it. That needs no server and no vLLM. It uses the same joint batching engine and budget table as the eval, but `--local-batch-size` defaults to 8, so set it to the eval's 64. Expect the eval's throughput per token, about 9k prefill tokens/s for Ministral.
  - Both scripts also need the training tasks and the repository clones (`--repos-dir`) on the VM. These are public GitHub repositories, so the VM can clone them itself; only the tasks file would be uploaded.
- **Recommendation.** Use `--backend local` first, on the stack that is already proven here. Try vLLM only if the local backend is too slow for the sample counts needed.
