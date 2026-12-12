"""Text backends and the bridge that lets the episode loop use them.

A backend turns rendered prompts into raw generations, with one interface:

  generate(prompts, n, max_tokens, temperature, seed, stop) ->
      [{"samples": [{"text", "finish_reason"}] * n,
        "usage": {"prompt_tokens", "completion_tokens", "cost"}}] * len(prompts)

`finish_reason` is "stop" (a stop token or stop string ended it; the backend may
have left it out of the text) or "length" (cut at max_tokens).

  CompletionsBackend  /v1/completions of a vLLM-compatible server (no chat template
                      on the server: the prompt is sent as rendered, special tokens
                      are kept in the output)
  LocalBackend        transformers in this process, batched across threads by
                      prompt length under a cache budget, one sampling generator
                      per sample; torch and transformers are imported on first use

TextChatClient(backend, adapter) gives the episode loop the `complete()` method of
scout.episode.ChatClient: it renders the conversation with the adapter, generates,
and parses the generation back into a message. The response keeps the raw text,
how it ended, the parse issues and whether the parsed message renders back to the
very text sampled ("canonical"). The native chat client stays for OpenRouter.
"""

from __future__ import annotations

import copy
import os
import sys
import threading
import time

from scout.chat import neutral_message
from scout.episode import HTTPClient, clean_text


class CompletionsBackend(HTTPClient):
    """/v1/completions of a vLLM-compatible server, with the retry policy of the chat client.

    `native_n`: ask for n samples in one request (vLLM); otherwise one request per
    sample, with seeds seed, seed+1, ... A server that returns fewer than n samples
    (OpenRouter ignores n) gets one request per missing sample, with seed+i for sample i.
    """

    path = "/completions"
    what = "completion"
    # vLLM sampling parameters: keep special tokens (harmony and Mistral tool calls are special
    # tokens) with no space added around them, keep the stop string, and do not add a BOS the
    # rendered prompt already has.
    SERVER_PARAMS = {
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "include_stop_str_in_output": True,
        "add_special_tokens": False,
    }

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        extra_body: dict | None = None,
        timeout: int = 300,
        max_retries: int = 4,
        title: str = "scout",
        backoff: float = 3.0,
        native_n: bool = True,
    ):
        super().__init__(
            base_url,
            model,
            api_key_env=api_key_env,
            extra_body=extra_body,
            timeout=timeout,
            max_retries=max_retries,
            title=title,
            backoff=backoff,
        )
        self.native_n = native_n

    @staticmethod
    def _shape_error(first: dict) -> str | None:
        return None if isinstance(first.get("text"), str) else "response has no text"

    def _body(self, prompt, n, max_tokens, temperature, seed, stop) -> dict:
        body = {
            "model": self.model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "n": n,
            **self.SERVER_PARAMS,
            **copy.deepcopy(self.extra_body),
        }
        if stop:
            body["stop"] = list(stop)
        if seed is not None:
            body["seed"] = seed
        return body

    def generate(
        self, prompts, n: int = 1, max_tokens: int = 8000, temperature: float = 1.0, seed=None, stop=()
    ) -> list:
        out = []
        for prompt in prompts:
            samples, usage = [], {"prompt_tokens": 0, "completion_tokens": 0, "cost": 0.0}

            def add(data):
                choices = sorted(
                    (c for c in data["choices"] if isinstance(c, dict)),
                    key=lambda c: c.get("index") if isinstance(c.get("index"), int) else 0,
                )
                samples.extend(
                    {"text": clean_text(c.get("text") or ""), "finish_reason": c.get("finish_reason")} for c in choices
                )
                u = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                for k in usage:
                    v = u.get(k)
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        usage[k] += v

            if self.native_n:
                add(self.request(self._body(prompt, n, max_tokens, temperature, seed, stop)))
            # one request per sample still missing: all of them without native n, the ones a server
            # that ignores n left out otherwise
            for i in range(len(samples), n):
                add(
                    self.request(
                        self._body(prompt, 1, max_tokens, temperature, None if seed is None else seed + i, stop)
                    )
                )
            out.append({"samples": samples[:n], "usage": usage})
        return out

    def fingerprint(self) -> dict:
        return {
            "kind": "completions",
            "model": self.model,
            "native_n": self.native_n,
            "server_params": self.SERVER_PARAMS,
            "extra_body": self.extra_body,
        }


DEFAULT_BATCH_TOKENS = 131072  # padded tokens per batch where the device budget table does not apply
STOP_LAG = 4  # decode steps the host may run ahead of the device before it reads whether every row has stopped

_HALO_KERNELS: str | None = None


def enable_halo_kernels() -> str:
    """Import Halo, when it is installed, before a model is built. Returns what happened.

    transformers reaches the fla kernels of Qwen3.5's 24 GatedDeltaNet layers through a
    funnel that, on its own, fails to import them and silently keeps the torch scan,
    about 10 times slower. Importing the `halo` package repairs the funnel
    (halo/kernels/hub_kernel_dispatch.py, agent-docs/models/qwen3_5.md). Halo's image
    and a checkout mounted in it both have `halo`. On a Colab VM with Halo's locked
    transformers 5.24.1 and fla 0.6.0 pip-installed and no `halo`, the funnel did reach
    fla's chunk and recurrent kernels (the profile's `kernel_functions`); a machine
    without fla runs the torch scan, slower with the same interface.

    Then Halo's FLA launch options, as Halo's own loader sets them: with
    HALO_FLA_L2NORM_FIXED_NB (set here unless the environment says otherwise) fla's q/k
    l2norm kernels drop the row count from their autotune key, so one compiled kernel
    serves every prefill instead of a compile and an autotune (8 to 9 s on an H200) at
    each new bucket of 4,096 tokens. Only the kernel's reduction order can change, within
    fp32 rounding (halo/kernels/fla_launch.py). The kernel compiles and tunes once, at the
    first prefill (forward only, in the model's dtype), not at load as Halo's trainer does
    for both directions and both half dtypes (35 s here). The outcome goes to stderr once,
    so a log shows which path a run took."""
    global _HALO_KERNELS
    if _HALO_KERNELS is None:
        try:
            import halo  # noqa: F401  (its package init installs the kernel dispatch)

            _HALO_KERNELS = "halo imported: hub kernels dispatched by Halo"
        except ImportError:
            # transformers 5.24.1 with fla 0.6.0 installed reaches fla's kernels on its own (Colab, 2026-12-08); without
            # fla it runs the torch scan. kernel_report says which one ran.
            _HALO_KERNELS = "halo not installed: transformers' own kernel lookup"
        except Exception as exc:  # a broken install must not stop an eval that can run without it
            _HALO_KERNELS = f"halo import failed ({type(exc).__name__}: {exc}): transformers' own kernel lookup"
        else:
            os.environ.setdefault("HALO_FLA_L2NORM_FIXED_NB", "1")
            try:
                from halo.kernels.fla_launch import apply_fla_launch_options, uses_fla_l2norm_fixed_nb

                apply_fla_launch_options()
                if uses_fla_l2norm_fixed_nb():
                    _HALO_KERNELS += "; fla l2norm on a constant NB"
            except ImportError:  # no fla here: nothing to set
                pass
            except Exception as exc:  # an fla release the patch does not know: the stock kernels still work
                _HALO_KERNELS += f"; fla launch options not set ({type(exc).__name__}: {exc})"
        print(f"[scout] {_HALO_KERNELS}", file=sys.stderr, flush=True)
    return _HALO_KERNELS


def kernel_report(model) -> dict:
    """{function: module of the code it runs} for the functions of the model's modeling module that run code
    from outside transformers and torch (fla, causal_conv1d, Halo's dispatch), or that transformers resolved to a
    kernel package at import, so a profile shows whether the fast kernels or the torch fallbacks ran."""
    import inspect

    mod = sys.modules.get(type(model).__module__)
    out = {}
    for name, fn in sorted(vars(mod).items()) if mod else []:
        if not inspect.isfunction(fn):
            continue
        if hasattr(fn, "__wrapped__"):  # a dispatching wrapper: the functions its closure can call
            try:
                found = inspect.getclosurevars(fn).nonlocals.values()
            except (TypeError, ValueError):
                found = ()
            mods = sorted({getattr(f, "__module__", None) or "?" for f in found if callable(f)})
            out[name] = ", ".join(mods) or "?"
        elif not (fn.__module__ or "").startswith(("transformers", "torch")):
            out[name] = fn.__module__
    return out


def load_model(model_id: str, dtype="auto", device_map=None, attn_implementation: str | None = None):
    """A causal LM from a Hugging Face id or a directory, in eval mode.

    The class is the one Halo trains and saves (halo/model_loading/model_preparation.py
    resolve_auto_model_class): AutoModelForImageTextToText when transformers maps the
    config's model_type to one, as for Ministral 3 (Mistral3ForConditionalGeneration)
    and Qwen3.5 (Qwen3_5ForConditionalGeneration), else AutoModelForCausalLM. For
    Qwen3.5, AutoModelForCausalLM would build the text-only Qwen3_5ForCausalLM, whose
    module names (model.layers.*) a LoRA trained on the multimodal class
    (model.language_model.layers.*) does not match. `device_map` needs accelerate (in
    Halo's image)."""
    enable_halo_kernels()
    import transformers
    from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES

    kw = {"dtype": dtype}
    if device_map:
        kw["device_map"] = device_map
    if attn_implementation:
        kw["attn_implementation"] = attn_implementation
    model_type = getattr(transformers.AutoConfig.from_pretrained(model_id), "model_type", None)
    if model_type in MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES:
        model = transformers.AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    else:
        try:
            model = transformers.AutoModelForCausalLM.from_pretrained(model_id, **kw)
        except ValueError:  # a composite checkpoint the mapping does not name
            model = transformers.AutoModelForImageTextToText.from_pretrained(model_id, **kw)
    return model.eval()


class RowSampler:
    """Logits processor that samples every row with its own generator.

    Gumbel-max over logits / temperature, which is exact temperature sampling (no
    top-k, no top-p): the chosen token keeps logit 0 and every other one gets -inf,
    so greedy decoding after it picks the sample. Row i draws from a generator seeded
    with seeds[i] on the logits' device, so its tokens depend on its own seed and
    logits only, never on which rows share the batch."""

    def __init__(self, seeds, temperature: float):
        self.seeds = list(seeds)
        self.temperature = float(temperature)
        self.generators = None

    def __call__(self, input_ids, scores):
        import torch

        if self.generators is None:
            self.generators = []
            for s in self.seeds:
                g = torch.Generator(device=scores.device)
                if s is None:
                    g.seed()
                else:
                    g.manual_seed(int(s))
                self.generators.append(g)
        f32 = torch.finfo(torch.float32)
        u = torch.stack([torch.rand(scores.shape[-1], generator=g, device=scores.device) for g in self.generators])
        u = u.clamp_(min=f32.tiny, max=1.0 - f32.eps)
        pick = (scores.float() / self.temperature - torch.log(-torch.log(u))).argmax(dim=-1)
        out = torch.full_like(scores, float("-inf"))
        out.scatter_(1, pick.unsqueeze(1), 0.0)
        return out


class PrefillClock:
    """Logits processor that leaves the scores as they are and notes when the first ones arrive.

    The first call comes right after the prefill forward pass, so with the device
    synchronized there it splits a `generate` call into prefill and decode time."""

    def __init__(self, sync):
        self.sync = sync
        self.at = None

    def __call__(self, input_ids, scores):
        if self.at is None:
            self.sync()
            self.at = time.monotonic()
        return scores


# Cache budget of the joint engine by total device memory, largest first: (at least this many GiB of device
# memory, GiB for the KV cache and recurrent states of one decode group, padded tokens per prefill forward).
# Chosen from the total memory, never the free memory, so a GPU type always gets the same plan. A device under
# the last row (and the CPU) keeps the old micro-batches of `max_batch_tokens`.
DEVICE_BUDGETS = (
    (130, 48, 65536),  # H200 (141 GB), B200 and larger
    (75, 20, 32768),  # H100 and A100 80 GB, RTX 6000 Pro (96 GB)
    # A100 40 GB (39.4 GiB), Colab's dev-eval GPU: an 8-9B model in bf16 takes 17 to 18 GiB. 16 GiB of cache ran
    # out of memory on 5 batches of a Ministral dev eval (two groups at once); 12 GiB did not (infra/colab/README.md).
    (35, 12, 16384),
)


def device_budget(total_bytes: int | None):
    """(cache bytes, prefill tokens) for a device with `total_bytes` of memory; None under every row of the table."""
    if total_bytes is None:
        return None
    for min_gib, cache_gib, prefill in DEVICE_BUDGETS:
        if total_bytes >= min_gib * 2**30:
            return cache_gib * 2**30, prefill
    return None


_ATTENTION_LAYERS = ("DynamicLayer",)
_LINEAR_LAYERS = ("LinearAttentionLayer",)
_JOINT_LAYERS = _ATTENTION_LAYERS + _LINEAR_LAYERS + ("LinearAttentionAndFullAttentionLayer",)


def _cache_forward(model, ids, mask, cache=None):
    """One forward pass with the cache: (logits of the last position, cache). Positions count the real tokens
    only, as `generate` counts them (attention mask cumsum, 0 on the left padding). `mask` covers the cached
    positions and `ids`."""
    import torch

    pos = (mask.long().cumsum(-1) - 1).masked_fill(mask == 0, 0)[:, -ids.shape[1] :]
    out = model(
        input_ids=ids,
        attention_mask=mask,
        position_ids=pos,
        cache=cache,
        use_cache=True,
        logits_to_keep=1,
        return_dict=True,
    )
    return out.logits[:, -1].to(dtype=torch.float32), out.cache


def cache_costs(model) -> dict:
    """Whether the joint engine can merge this model's cache, and what it costs: bytes per cached token and per
    row (recurrent and convolution states), read from the cache of a 2-token forward pass.

    The joint engine merges caches of full-attention layers (keys and values, left-padded to a common length) and
    of linear-attention layers (fixed-size states). Sliding-window, static, quantized or other layers keep
    `generate`."""
    import torch

    device = next(model.parameters()).device
    with torch.no_grad():
        ids = torch.zeros((1, 2), dtype=torch.long, device=device)
        _, cache = _cache_forward(model, ids, torch.ones_like(ids))
    layers = getattr(cache, "layers", None)
    kinds = sorted({type(layer).__name__ for layer in layers or []})
    if not layers or any(k not in _JOINT_LAYERS for k in kinds):
        return {"joint": False, "layers": kinds, "kv_bytes_per_token": None, "state_bytes_per_row": None}
    per_token = per_row = 0
    for layer in layers:
        keys = getattr(layer, "keys", None)
        if isinstance(keys, torch.Tensor) and keys.numel():
            per_token += sum(t.element_size() * t.numel() // t.shape[-2] for t in (layer.keys, layer.values))
        for states in (getattr(layer, "conv_states", None) or {}, getattr(layer, "recurrent_states", None) or {}):
            per_row += sum(t.element_size() * t.numel() for t in states.values() if isinstance(t, torch.Tensor))
    return {"joint": True, "layers": kinds, "kv_bytes_per_token": per_token, "state_bytes_per_row": per_row}


_ROOM_CLASSES: dict = {}


def _room_class(cls, update):
    """`cls` (a cache layer class) with `update` replaced. A subclass, not a bound method stored on the layer: that
    would be a reference cycle, and the cache (tens of GB of device memory) would outlive its batch until Python's
    cycle collector happened to run."""
    cls = getattr(cls, "_room_base", cls)
    key = (cls, update)
    if key not in _ROOM_CLASSES:
        _ROOM_CLASSES[key] = type(f"Room{cls.__name__}", (cls,), {"update": update, "_room_base": cls})
    return _ROOM_CLASSES[key]


def _static_update(self, key_states, value_states, *args, **kwargs):
    """Write the step's keys and values at column `_t` (a device tensor) of the room and attend over all of it, the
    mask hiding the columns not written yet: fixed shapes and addresses, so the step can be a CUDA graph."""
    self._room_keys.index_copy_(2, self._t, key_states)
    self._room_values.index_copy_(2, self._t, value_states)
    return self._room_keys, self._room_values


class StaticStep:
    """One decode step over a merged cache (`merge_caches`) with fixed shapes: every input lives in a buffer of
    its own (the token, its position, a 4D attention mask over the whole room, the column it writes), so on a GPU
    the forward pass is captured once as a CUDA graph and replayed at each step, one launch instead of the ~1,700
    kernel launches of transformers' eager forward that bound a step at ~70 ms.

    The arithmetic is the eager step's: the token at its row's next position (real tokens so far), its keys and
    values written at the room's next column, attention over the room with the not-yet-written columns masked out
    (exactly zero weight), the logits of that position. Capture failing for any reason leaves the eager forward
    on the same buffers."""

    def __init__(self, model, cache, mask2d, room: int, graph: bool):
        import torch

        rows, width = mask2d.shape
        dev = mask2d.device
        self.model, self.cache = model, cache
        self.ids = torch.zeros((rows, 1), dtype=torch.long, device=dev)
        self.pos = mask2d.long().sum(-1, keepdim=True)  # the next token's position: its row's real tokens so far
        self.t = torch.full((1,), width, dtype=torch.long, device=dev)  # the room column it is written to
        self.mask = torch.zeros((rows, 1, 1, room), dtype=torch.bool, device=dev)
        self.mask[:, 0, 0, :width] = mask2d.bool()
        for layer in cache.layers:
            if getattr(layer, "_room_keys", None) is not None:
                layer.__class__ = _room_class(type(layer), _static_update)
                layer._t = self.t
                layer.keys, layer.values = layer._room_keys, layer._room_values
        self.graph = self.out = None
        self.capture_error = None
        if graph:
            self._capture()

    def _forward(self):
        return self.model(
            input_ids=self.ids,
            attention_mask=self.mask,
            position_ids=self.pos,
            cache=self.cache,
            use_cache=True,
            logits_to_keep=1,
            return_dict=True,
        ).logits

    def _capture(self) -> None:
        import torch

        # The warm-up pass runs for real (Triton autotunes, cuBLAS sets up) and moves the recurrent and convolution
        # states on; they are put back after. Its keys and values land in the column the first step overwrites.
        saved = [
            (states, k, t.clone())
            for layer in self.cache.layers
            for states in (getattr(layer, "conv_states", None) or {}, getattr(layer, "recurrent_states", None) or {})
            for k, t in states.items()
            if isinstance(t, torch.Tensor)
        ]
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                self._forward()
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                self.out = self._forward()
            self.graph = graph
        except Exception as exc:  # the eager forward on the same buffers is the same step, slower
            self.graph, self.out = None, None
            self.capture_error = f"{type(exc).__name__}: {str(exc)[:200]}"
        finally:
            for states, k, t in saved:
                states[k].copy_(t)

    def __call__(self, tokens):
        """Logits (float32, a copy) of the next position after feeding `tokens` (one per row)."""
        import torch

        self.ids.copy_(tokens[:, None])
        self.mask.index_fill_(3, self.t, True)
        if self.graph is not None:
            self.graph.replay()
            logits = self.out
        else:
            logits = self._forward()
        self.t += 1
        self.pos += 1
        return logits[:, -1].to(dtype=torch.float32, copy=True)


def _reserved_update(self, key_states, value_states, *args, **kwargs):
    """DynamicLayer.update into the room `merge_caches` reserved: no copy of the whole cache per step."""
    end = self._used + key_states.shape[-2]
    if end > self._room_keys.shape[-2]:  # past the reserved room: grow as DynamicLayer does
        import torch

        self.keys = torch.cat([self.keys, key_states], dim=-2)
        self.values = torch.cat([self.values, value_states], dim=-2)
    else:
        self._room_keys[:, :, self._used : end] = key_states
        self._room_values[:, :, self._used : end] = value_states
        self.keys, self.values = self._room_keys[:, :, :end], self._room_values[:, :, :end]
    self._used = end
    return self.keys, self.values


def merge_caches(parts: list, width: int, room: int | None = None):
    """One cache for the rows of `parts` (caches of consecutive prefill chunks, in order).

    Keys and values go right-aligned at `width` positions (the attention mask hides the zeros on the left) in a
    tensor with room for `room` positions, so the decode steps write into it instead of copying the whole cache
    each step as DynamicLayer does; states are concatenated. Returns the first part's cache object, holding every
    row; the other parts are emptied layer by layer, so the memory peak is one layer over the merged cache."""
    import torch

    room = max(room or width, width)
    base = parts[0]
    for i, layer in enumerate(base.layers):
        same = [p.layers[i] for p in parts]
        keys = getattr(layer, "keys", None)
        if isinstance(keys, torch.Tensor) and keys.numel():
            for name in ("keys", "values"):
                ts = [getattr(x, name) for x in same]
                rows = sum(t.shape[0] for t in ts)
                buf = ts[0].new_zeros((rows, ts[0].shape[1], room, ts[0].shape[3]))
                r = 0
                for x, t in zip(same, ts, strict=False):
                    buf[r : r + t.shape[0], :, width - t.shape[-2] : width] = t
                    r += t.shape[0]
                    setattr(x, name, None)
                del ts
                setattr(layer, "_room_" + name, buf)
                setattr(layer, name, buf[:, :, :width])
            layer._used = width
            layer.__class__ = _room_class(type(layer), _reserved_update)
        for attr in ("conv_states", "recurrent_states"):
            states = getattr(layer, attr, None)
            for k, t in list((states or {}).items()):
                if isinstance(t, torch.Tensor) and len(same) > 1:
                    merged = torch.cat([getattr(x, attr)[k] for x in same])
                    for x in same:
                        getattr(x, attr)[k] = None
                    states[k] = merged
    return base


class LocalBackend:
    """transformers generation in this process.

    Every `generate` call is one request of n jobs (one per sample). A worker thread
    takes the pending requests, groups their jobs by sampling parameters, sorts each
    group by prompt length and packs it into decode batches of at most `batch_size`
    rows under a cache budget (`plan`). When the worker takes the pending requests:

      free mode (default)    `batch_wait` seconds after the first one arrives, or as
                             soon as `batch_size` jobs wait
      rounds (open_rounds)   once each of the n participants has a request pending
                             or has left (`leave`); the batches then depend only on
                             what the participants asked, never on thread timing

    Two engines run a decode batch (`resolve_budget` picks one per model):

      joint      the rows are prefilled in chunks of at most `prefill_tokens` padded
                 tokens, their caches merged (`merge_caches`), and every row of the
                 batch decodes in one loop. A batch costs as many decode steps as its
                 longest reply, so few large batches cost far fewer steps than many
                 small ones, without padding every prefill to the batch's longest
                 prompt. For models whose cache has only full-attention and
                 linear-attention layers (Qwen3.5, Ministral 3).
      generate   one `model.generate` per batch, for any other model (gpt-oss, whose
                 sliding-window layers the merge does not handle).

    Budgets: on a device of `DEVICE_BUDGETS` the joint engine packs a batch under the
    table's cache bytes (rows x (longest prompt + max_tokens) x bytes per cached token,
    plus each row's states) and prefills under the table's tokens; elsewhere, or with
    `max_batch_tokens` given, under `max_batch_tokens` padded tokens, rows x (longest
    prompt + max_tokens), as the generate engine always does.

    Sampling is plain temperature sampling (`RowSampler`), each job with its own
    generator seeded from its seed (seed + i for sample i), so a sample does not
    depend on its batch, up to the numerics of the batched forward pass. Temperature 0
    is greedy. Prompts are tokenized as rendered, without adding special tokens (the
    template writes the BOS it needs).

    `model` and `tokenizer` may be passed already loaded; otherwise they load from
    `model_id` on first use (`load_model`).

    `profile`: keep, per round, the seconds the worker waited for it (the episodes'
    tools and parsing), and per micro-batch its rows, padding, prefill and decode
    seconds, decode steps and peak device memory (`take_profile`). It synchronizes the
    device once per micro-batch and changes no output.
    """

    def __init__(
        self,
        model_id: str,
        model=None,
        tokenizer=None,
        batch_size: int = 8,
        dtype: str = "auto",
        device_map: str | None = "auto",
        batch_wait: float = 0.05,
        max_batch_tokens: int | None = None,
        prefill_tokens: int | None = None,
        engine: str = "auto",
        cuda_graphs: bool = True,
        profile: bool = False,
    ):
        if engine not in ("auto", "generate"):
            raise ValueError(f"engine {engine!r}: auto or generate")
        self.model_id = model_id
        self.model = model
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.max_batch_tokens = max_batch_tokens
        self.prefill_tokens = prefill_tokens
        self.engine = engine
        self.cuda_graphs = cuda_graphs
        self.static_steps = True
        self._graph_note = None  # why capture failed, reported once
        self.budget = None  # resolve_budget, once the model is loaded
        self.dtype = dtype
        self.device_map = device_map
        self.batch_wait = batch_wait
        self.extra_body = {}
        self._cv = threading.Condition()
        self._pending: list = []  # requests, each (group, list of jobs)
        self._groups: dict = {}  # group -> participants still in, for the groups in rounds
        self._local = threading.local()  # the group the calling thread joined
        self._closed = False
        self._worker = None
        self._lock = threading.Lock()
        self.profile = [] if profile else None  # one record per round
        self._idle_since = None  # when the worker last finished a round (or rounds opened)

    # -- loading -----------------------------------------------------------
    def _load(self):
        import transformers

        if self.tokenizer is None:
            self.tokenizer = transformers.AutoTokenizer.from_pretrained(self.model_id)
        if self.model is None:
            self.model = load_model(self.model_id, dtype=self.dtype, device_map=self.device_map)

    # -- rounds ------------------------------------------------------------
    def open_rounds(self, n: int, group=None) -> None:
        """From now on, run a round of `group` once each of its `n` participants has a request pending or has
        left. Several groups may be open at once: a round holds one group's requests only, so its batches depend
        on that group alone, and one group's rounds run while another's participants are busy. A thread's requests
        belong to the group it joined (`join`), else to group None."""
        with self._cv:
            if group in self._groups:
                raise RuntimeError(f"rounds of group {group!r} already open")
            if any(tag == group for tag, _ in self._pending):
                raise RuntimeError("open_rounds with requests pending")
            self._groups[group] = n
            if self._idle_since is None:
                self._idle_since = time.monotonic()
            self._cv.notify_all()

    def join(self, group) -> None:
        """The calling thread's requests belong to `group` from now on."""
        self._local.group = group

    def leave(self, group=None) -> None:
        """A participant of `group` that will make no more requests in its rounds."""
        with self._cv:
            if not self._groups.get(group):
                raise RuntimeError("leave without a participant left")
            self._groups[group] -= 1
            self._cv.notify_all()

    def close_rounds(self, group=None) -> None:
        """Back to free mode for `group`'s requests (every participant must have left)."""
        with self._cv:
            if self._groups.get(group):
                raise RuntimeError(f"close_rounds with {self._groups[group]} participants still in")
            self._groups.pop(group, None)
            self._cv.notify_all()

    def close(self) -> None:
        """Stop the worker thread and drop the model (a long-lived process may build several backends)."""
        with self._cv:
            self._closed = True
            self._cv.notify_all()
        if self._worker is not None:
            self._worker.join(60)
        self.model = None

    # -- public interface --------------------------------------------------
    def generate(
        self, prompts, n: int = 1, max_tokens: int = 8000, temperature: float = 1.0, seed=None, stop=()
    ) -> list:
        with self._lock:
            if self._closed:
                raise RuntimeError("generate on a closed LocalBackend")
            if self._worker is None:
                self._load()
                if hasattr(self.model, "parameters"):  # a real model (tests may pass a stand-in)
                    self.resolve_budget()
                self._worker = threading.Thread(target=self._serve, daemon=True)
                self._worker.start()
        key = (max_tokens, float(temperature), tuple(stop))
        jobs = [
            {"prompt": p, "key": key, "seed": None if seed is None else seed + i, "done": threading.Event()}
            for p in prompts
            for i in range(n)
        ]
        with self._cv:
            self._pending.append((getattr(self._local, "group", None), jobs))
            self._cv.notify_all()
        for job in jobs:
            job["done"].wait()
            if "error" in job:
                raise job["error"]
        out = []
        for k in range(len(prompts)):
            mine = jobs[k * n : (k + 1) * n]
            out.append(
                {
                    "samples": [j["sample"] for j in mine],
                    "usage": {
                        "prompt_tokens": mine[0]["prompt_tokens"] if mine else 0,
                        "completion_tokens": sum(j["completion_tokens"] for j in mine),
                        "cost": 0.0,
                    },
                }
            )
        return out

    def fingerprint(self) -> dict:
        return {
            "kind": "local",
            "model": self.model_id,
            "sampling": "temperature only (no top-k, no top-p), one generator per sample",
            "batch_size": self.batch_size,
            "max_batch_tokens": self.max_batch_tokens,
            "prefill_tokens": self.prefill_tokens,
            "engine": self.engine,
            "cuda_graphs": self.cuda_graphs,
        }

    def take_profile(self, group=None) -> list:
        """The round records of `group` gathered since the last call (empty without `profile`)."""
        with self._cv:
            if self.profile is None:
                return []
            out = [r for r in self.profile if r["group"] == group]
            self.profile = [r for r in self.profile if r["group"] != group]
        return out

    # -- worker --------------------------------------------------------------
    def _take(self):
        """Wait for the next round of a group in rounds, or a short gathering window for the other requests (free
        mode); return (group, its jobs), the group None for free mode, or None once closed."""
        with self._cv:
            while True:
                if self._closed:
                    return None
                for group, left in self._groups.items():
                    waiting = sum(1 for tag, _ in self._pending if tag == group)
                    if waiting and waiting >= left:
                        return group, self._pop(lambda tag: tag == group)
                if any(tag not in self._groups for tag, _ in self._pending):
                    end = time.monotonic() + self.batch_wait
                    while (
                        sum(len(r) for tag, r in self._pending if tag not in self._groups) < self.batch_size
                        and (left := end - time.monotonic()) > 0
                    ):
                        self._cv.wait(left)
                    return None, self._pop(lambda tag: tag not in self._groups)
                self._cv.wait()

    def _pop(self, chosen) -> list:
        """The jobs of the pending requests whose group passes `chosen`, removed from the queue (lock held)."""
        taken = [r for tag, r in self._pending if chosen(tag)]
        self._pending = [(tag, r) for tag, r in self._pending if not chosen(tag)]
        return [job for request in taken for job in request]

    def _serve(self):
        while True:
            got = self._take()
            if got is None:
                return
            group, jobs = got
            taken = time.monotonic()
            rnd = None
            if self.profile is not None:
                rnd = {
                    "group": group,
                    "rows": len(jobs),
                    "batches": [],
                    "wait_s": None if self._idle_since is None else taken - self._idle_since,
                }
            try:
                batches = self.plan(jobs)
            except Exception as e:  # handed to the waiting callers
                batches = [jobs]
                for job in jobs:
                    job["error"] = e
            if rnd is not None:
                rnd["plan_s"] = time.monotonic() - taken
            for batch in batches:
                if batch and "error" not in batch[0]:
                    try:
                        recs = self._run_batch(batch)
                        if rnd is not None:
                            rnd["batches"].extend(recs or [])
                    except Exception as e:
                        for job in batch:
                            job["error"] = e
                for job in batch:
                    job["done"].set()
            self._idle_since = time.monotonic()
            if rnd is not None:
                rnd["busy_s"] = self._idle_since - taken
                with self._cv:
                    if self.profile is not None:
                        self.profile.append(rnd)

    def encode(self, prompt: str) -> list:
        return self.tokenizer(prompt, add_special_tokens=False)["input_ids"]

    def _fits(self, rows: int, width: int, max_tokens: int) -> bool:
        """Whether a decode batch of `rows` rows, the longest prompt `width` tokens, fits the budget: the bytes of
        its cache (padded rows x (width + max_tokens) tokens, plus each row's states) with the joint engine on a
        device of the budget table, else `max_batch_tokens` padded tokens."""
        b = self.budget or {}
        if b.get("cache_bytes"):
            return (
                rows * ((width + max_tokens) * b["kv_bytes_per_token"] + b["state_bytes_per_row"]) <= b["cache_bytes"]
            )
        return rows * (width + max_tokens) <= self.batch_tokens

    @property
    def batch_tokens(self) -> int:
        return self.max_batch_tokens if self.max_batch_tokens else DEFAULT_BATCH_TOKENS

    def plan(self, jobs: list) -> list:
        """Decode batches of `jobs`: grouped by sampling parameters, sorted by prompt length
        (then seed and text, so the plan depends only on the jobs), and packed under
        `batch_size` rows and the cache budget (`_fits`). A job over the budget on its
        own runs alone."""
        for job in jobs:
            job["ids"] = self.encode(job["prompt"])
        groups: dict = {}
        for job in jobs:
            groups.setdefault(job["key"], []).append(job)
        batches = []
        for key in sorted(groups, key=repr):
            max_tokens = key[0]
            batch, width = [], 0
            for job in sorted(
                groups[key], key=lambda j: (len(j["ids"]), -1 if j["seed"] is None else j["seed"], j["prompt"])
            ):
                w = max(width, len(job["ids"]))
                full = len(batch) >= self.batch_size or not self._fits(len(batch) + 1, w, max_tokens)
                if batch and full:
                    batches.append(batch)
                    batch, w = [], len(job["ids"])
                batch.append(job)
                width = w
            if batch:
                batches.append(batch)
        return batches

    def prefill_chunks(self, lengths: list) -> list:
        """(start, end) slices of a decode batch's rows (sorted by length) for the prefill forward passes: at most
        `batch_size` rows and `prefill_tokens` padded tokens each (a row over the budget on its own goes alone)."""
        limit = (self.budget or {}).get("prefill_tokens") or self.prefill_tokens or self.batch_tokens
        chunks, start, width = [], 0, 0
        for i, n in enumerate(lengths):
            w = max(width, n)
            if i > start and (i - start >= self.batch_size or (i - start + 1) * w > limit):
                chunks.append((start, i))
                start, w = i, n
            width = w
        if lengths:
            chunks.append((start, len(lengths)))
        return chunks

    def resolve_budget(self) -> dict:
        """The engine and budgets for the loaded model on its device, fixed for the backend's life.

        joint     the model's cache merges (`cache_costs`): prefill in chunks of at most
                  `prefill_tokens` padded tokens, then one decode loop for the whole batch
        generate  any other model: one `model.generate` per batch

        On a device of `DEVICE_BUDGETS`, the joint engine's batches are bounded by the cache
        bytes of the table and its prefill by the table's tokens, unless `max_batch_tokens` or
        `prefill_tokens` were given; elsewhere by `max_batch_tokens` (default 131,072) padded tokens."""
        if self.budget is not None:
            return self.budget
        import torch

        device = next(self.model.parameters()).device
        total = torch.cuda.get_device_properties(device).total_memory if device.type == "cuda" else None
        costs = cache_costs(self.model) if self.engine == "auto" else {"joint": False, "layers": None}
        b = {
            "engine": "joint" if costs["joint"] else "generate",
            "device_total_bytes": total,
            "kv_bytes_per_token": costs.get("kv_bytes_per_token"),
            "state_bytes_per_row": costs.get("state_bytes_per_row"),
            "cache_layers": costs.get("layers"),
            "cache_bytes": None,
            "prefill_tokens": self.prefill_tokens,
            "batch_tokens": self.batch_tokens,
        }
        table = device_budget(total)
        if b["engine"] == "joint" and table:
            if not self.max_batch_tokens:
                b["cache_bytes"] = table[0]
            b["prefill_tokens"] = self.prefill_tokens or table[1]
        self.budget = b
        return b

    def stop_token_ids(self, stop) -> list:
        """Token ids of the stop strings that are single tokens, plus the tokenizer's eos."""
        ids = []
        for s in stop:
            t = self.tokenizer.convert_tokens_to_ids(s)
            if isinstance(t, int) and t != self.tokenizer.unk_token_id:
                ids.append(t)
        if self.tokenizer.eos_token_id is not None:
            ids.append(self.tokenizer.eos_token_id)
        return sorted(set(ids))

    def _run_batch(self, batch) -> list:
        """Generate every job of a decode batch; returns its profile records (none without `profile`).

        Out of device memory, the batch runs again as two halves, down to one row: a row's sample does not depend
        on its batch, so only the speed changes. The budget table is meant to make this rare."""
        import torch

        try:
            return self._run_rows(batch)
        except torch.OutOfMemoryError:
            if len(batch) == 1:
                raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"[scout] out of device memory on a batch of {len(batch)} rows; running it as two halves",
            file=sys.stderr,
            flush=True,
        )
        half = len(batch) // 2
        return self._run_batch(batch[:half]) + self._run_batch(batch[half:])

    def _run_rows(self, batch) -> list:
        import torch

        tok, model = self.tokenizer, self.model
        max_tokens, temperature, stop = batch[0]["key"]
        enc = [j["ids"] if "ids" in j else self.encode(j["prompt"]) for j in batch]
        stop_ids = self.stop_token_ids(stop)
        pad = tok.pad_token_id if tok.pad_token_id is not None else stop_ids[0]
        width = max(len(e) for e in enc)
        device = getattr(model, "device", None)
        cuda = device is not None and torch.device(device).type == "cuda"
        sync = torch.cuda.synchronize if cuda else (lambda: None)
        rec = None
        if self.profile is not None:
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            sync()
            rec = {
                "rows": len(batch),
                "width": width,
                "prompt_tokens": sum(len(e) for e in enc),
                "started": time.monotonic(),
            }
        sampler = RowSampler([j["seed"] for j in batch], temperature) if temperature > 0 else None
        engine = self.resolve_budget()["engine"]
        with torch.no_grad():
            if engine == "joint":
                new_rows = self._decode_joint(enc, max_tokens, stop_ids, pad, sampler, device, sync, rec)
            else:
                new_rows = self._decode_generate(enc, max_tokens, stop_ids, pad, sampler, device, sync, rec)
        if rec is not None:
            sync()
            ended, started = time.monotonic(), rec.pop("started")
            prefill_end = rec.pop("prefill_end", None) or ended
            steps = rec.pop("steps")
            rec.update(
                engine=engine,
                padding_share=1 - rec["prompt_tokens"] / (len(batch) * width) if width else 0.0,
                prefill_s=prefill_end - started,
                decode_s=ended - prefill_end,
                decode_steps=steps,
                s_per_step=(ended - prefill_end) / max(1, steps - 1),
                peak_gb=torch.cuda.max_memory_allocated(device) / 2**30 if cuda else None,
                new_tokens=[],
            )
        for job, e, new in zip(batch, enc, new_rows, strict=False):
            cut = next((i for i, t in enumerate(new) if t in stop_ids), None)
            finish = "stop" if cut is not None else "length"
            new = new if cut is None else new[: cut + 1]
            text = tok.decode(new, skip_special_tokens=False)
            for s in stop:  # stop strings that are not single tokens
                at = text.find(s)
                if at != -1 and cut is None:
                    text, finish = text[: at + len(s)], "stop"
            job["sample"] = {"text": text, "finish_reason": finish}
            job["prompt_tokens"], job["completion_tokens"] = len(e), len(new)
            if rec is not None:
                rec["new_tokens"].append(len(new))
        for job in batch:
            job.pop("ids", None)
        return [rec] if rec is not None else []

    @staticmethod
    def _left_pad(enc, width, pad, device):
        import torch

        ids = torch.tensor([[pad] * (width - len(e)) + e for e in enc])
        mask = torch.tensor([[0] * (width - len(e)) + [1] * len(e) for e in enc])
        return (ids.to(device), mask.to(device)) if device is not None else (ids, mask)

    def _decode_generate(self, enc, max_tokens, stop_ids, pad, sampler, device, sync, rec) -> list:
        """One `model.generate` over the batch: left padding, KV cache, logits of the last position only."""
        width = max(len(e) for e in enc)
        ids, mask = self._left_pad(enc, width, pad, device)
        # Greedy over the processor's choice: the sampling itself is RowSampler's.
        gen = {"max_new_tokens": max_tokens, "eos_token_id": stop_ids, "pad_token_id": pad, "do_sample": False}
        processors = []
        if rec is not None:
            clock = PrefillClock(sync)
            processors.append(clock)  # first, so it sees the scores before any processor
        if sampler is not None:
            processors.append(sampler)
        if processors:
            gen["logits_processor"] = processors
        outs = self.model.generate(input_ids=ids, attention_mask=mask, **gen)
        if rec is not None:
            rec["prefill_end"], rec["steps"] = clock.at, outs.shape[1] - width
        return [row[width:].tolist() for row in outs]

    def _decode_joint(self, enc, max_tokens, stop_ids, pad, sampler, device, sync, rec) -> list:
        """Prefill the rows in chunks (`prefill_chunks`), merge their caches, then decode every row together until
        each has a stop token or max_tokens tokens. Each step is what `generate` does for a row: the logits of its
        last position in float32, the sampler's choice (greedy without one), the padding token once the row has
        stopped."""
        import torch

        width = max(len(e) for e in enc)
        parts, first = [], []
        for a, b in self.prefill_chunks([len(e) for e in enc]):
            w = max(len(e) for e in enc[a:b])
            ids, mask = self._left_pad(enc[a:b], w, pad, device)
            logits, cache = _cache_forward(self.model, ids, mask)
            parts.append(cache)
            first.append(logits)
        cache = merge_caches(parts, width, width + max_tokens)
        del parts
        logits = torch.cat(first)
        del first
        _, mask = self._left_pad(enc, width, pad, device)
        static = None
        # a boolean 4D mask is SDPA's format; `static_steps` False keeps the plain loop (checks and benches)
        if self.static_steps and getattr(self.model.config, "_attn_implementation", None) == "sdpa":
            static = StaticStep(
                self.model, cache, mask, width + max_tokens, graph=self.cuda_graphs and logits.device.type == "cuda"
            )
            if static.capture_error and self._graph_note is None:
                self._graph_note = static.capture_error
                print(
                    f"[scout] CUDA graph capture failed, decoding eagerly: {static.capture_error}",
                    file=sys.stderr,
                    flush=True,
                )
        if rec is not None:
            sync()
            rec["prefill_end"] = time.monotonic()
            rec["cuda_graph"] = static is not None and static.graph is not None
        stops = torch.tensor(stop_ids, device=logits.device)
        done = torch.zeros(len(enc), dtype=torch.bool, device=logits.device)
        ones = torch.ones((len(enc), 1), dtype=mask.dtype, device=mask.device)
        # On a GPU, whether every row has stopped is read STOP_LAG steps late: each step copies the flag to host
        # memory and records an event, and the host waits on the event of STOP_LAG steps before, so it queues
        # work ahead without ever running unbounded (a CUDA graph replay never blocks it). The few steps past the
        # last stop only append padding, cut off below.
        lagged = logits.device.type == "cuda"
        if lagged:
            flags = torch.zeros(STOP_LAG, dtype=torch.bool, pin_memory=True)
            events = [None] * STOP_LAG
        out = []
        for step in range(max_tokens):
            scores = sampler(None, logits) if sampler is not None else logits
            nxt = torch.where(done, pad, scores.argmax(dim=-1))
            out.append(nxt)
            done |= torch.isin(nxt, stops)
            if step + 1 == max_tokens:
                break
            if lagged:
                slot = step % STOP_LAG
                if events[slot] is not None:
                    events[slot].synchronize()
                    if bool(flags[slot]):
                        break
                flags[slot].copy_(done.all(), non_blocking=True)
                events[slot] = torch.cuda.Event()
                events[slot].record()
            elif bool(done.all()):
                break
            if static is not None:
                logits = static(nxt)
            else:
                mask = torch.cat([mask, ones], dim=-1)
                logits, cache = _cache_forward(self.model, nxt[:, None], mask, cache)
        if rec is not None:
            rec["steps"] = len(out)
        return torch.stack(out, dim=1).tolist()


class TextChatClient:
    """The episode loop's client interface (`complete`) over a text backend and a chat adapter."""

    def __init__(self, backend, adapter):
        self.backend = backend
        self.adapter = adapter
        name = getattr(backend, "model", None)  # LocalBackend.model is the loaded module; its id is model_id
        self.model = name if isinstance(name, str) else getattr(backend, "model_id", None)
        self.extra_body = copy.deepcopy(getattr(backend, "extra_body", None) or {})

    def complete(self, messages, tools, tool_choice, temperature, max_tokens, seed=None) -> dict:
        """One generation, as a chat-completion-shaped response.

        Raw text has no `tool_choice`; "none" (the final phase) is enforced through the
        prompt instead: `adapter.render_final` (gpt-oss: the final channel's header is
        already written; Ministral: no tools declared). A tool call the model still
        makes is answered with an error by the episode loop, as with a chat endpoint."""
        final = tool_choice == "none"
        if final:
            tools = self.adapter.final_tools(tools)
            prompt = self.adapter.render_final(messages, tools)
        else:
            prompt = self.adapter.render(messages, tools, add_generation_prompt=True)
        res = self.backend.generate(
            [prompt], n=1, max_tokens=max_tokens, temperature=temperature, seed=seed, stop=self.adapter.stop
        )[0]
        return self.response(
            messages, tools, prompt, res["samples"][0], res["usage"], prefix=self.adapter.final_prefix if final else ""
        )

    def response(self, messages, tools, prompt: str, sample: dict, usage: dict, prefix: str = "") -> dict:
        """Chat-completion-shaped response for one sample generated after `prompt`.

        `prefix` is the part of the assistant turn the prompt already ends with (the
        forced final header): the turn is `prefix + sample text`. `tools` are the ones
        `prompt` declares. `raw` keeps the sampled text alone, and the prefix when there is one."""
        text, finish = sample["text"], sample.get("finish_reason")
        finished = finish == "stop"
        parsed = self.adapter.parse(prefix + text, finished)
        msg = neutral_message(parsed)
        try:
            full = self.adapter.render(messages + [msg], tools, add_generation_prompt=False)
            canonical = full == prompt[: len(prompt) - len(prefix)] + self.adapter.closed_text(prefix + text, finished)
        except Exception:  # a message the template refuses: the episode goes on, the row is unusable
            canonical = None
        raw = {
            "text": text,
            "finish_reason": finish,
            "issues": parsed["issues"],
            "truncated": parsed["truncated"],
            "canonical": canonical,
        }
        if prefix:
            raw["prefix"] = prefix
        return {"choices": [{"message": msg, "finish_reason": finish}], "usage": dict(usage), "raw": raw}

    def fingerprint(self) -> dict:
        return {"kind": "text", "backend": self.backend.fingerprint(), "adapter": self.adapter.fingerprint()}
