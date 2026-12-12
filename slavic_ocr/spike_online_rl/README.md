# Online-RL spike: can vLLM serve a Halo export of Mistral Small 4?

Halo 1.3.0 has no online GRPO for Mistral 4. vLLM 0.32.0 has no class for a transformers-format Mistral 4 text
tower, so the rollout server can't load a Halo export or take Halo's weight pushes
(`agent-docs/models/mistral4.md` → Serving). The public release only serves because vLLM routes its Mistral-native
files to DeepSeek-V3 code. This spike checks two ways around that on our own Modal account, before we ask
White Circle anything.

## What one run measures, per route

1. **Loads.** vLLM loads the BF16 checkpoint, which has the same format and tensor names as a Halo export.
2. **Agrees with the trainer.** Per-token log-probs are compared with transformers, which is the code Halo trains, on 7 teacher-forced probes:
   - 4 OCR crops (2 modern, 2 pre-1918) with their true transcriptions;
   - 2 text-only turns;
   - 1 long text that runs past position 8192, where Mistral 4's llama-4 query scale steps. It cycles through the 16
     eval transcriptions about fifteen times, so most of it repeats what came before.
   For importance ratios, the answer tokens matter most. Where transformers is sure of the next token (p ≥ 0.9), bf16
   noise cannot move a correct second stack to another token, so agreement there is the fidelity check. Elsewhere a
   bf16 MoE differs a lot with no bug at all: Halo measured 0.3–0.7 nats between bf16 and fp32 runs of the same
   transformers MoE code on low-probability text, from routing flips that compound through the layers.
   The report also marks **repeats** (the 8 tokens before and the token itself already appeared in the probe, so a
   working model copies it) and shows each side's own accuracy there, along the long probe too. In run
   20261202-165257 neither side copied the long probe's repeats (transformers 51%, vLLM 62%) while both copied the
   short probes' perfectly; their 77% agreement there measured a model that is unsure in both stacks, not a vLLM gap.
   vLLM gets image prompts as text; that run gave each one token fewer than transformers, most likely a missing BOS.
   The runner now asks vLLM whether it adds BOS to such a prompt and keeps the template's own when it does not.
3. **Weight updates land.** Checkpoint tensors go through vLLM's own weight-transfer protocol under their hub names. That's start, update, finish, the same layerwise reload Halo's NCCL sync drives; only the transport is disk instead of NCCL.
   - One pass sends one of every tensor name. It must load without errors and change nothing.
   - Each tensor of the first decoder layer, three of the last, and each non-layer group (vision tower, projector, embeddings, final norm, LM head) is then zeroed and resent. The output must move when a tensor is zeroed, and return when the original is resent. Halo found vLLM silently keeping old expert weights on GPT-OSS; this is that check.
4. **Variants, one change at a time.** On the same loaded models, each side re-scores the probes with one thing
   changed, then undoes it: vLLM `no_mscale` (attention logits without YaRN's mscale², see below) and `torch_rope`
   (PyTorch rotary instead of FlashInfer's kernel); transformers `eager` (eager attention instead of SDPA) and
   `no_mscale`. The report shows every vLLM forward against every transformers forward, and each forward's own
   accuracy on repeats, log-likelihood of novel text and of the true OCR transcriptions, and (vLLM) greedy CER.
5. **Speed and an OCR sanity check.**
   - Greedy OCR on the 16 smoke crops, with CER.
   - Then 16 × 4 samples at temperature 1, roughly the shape of a rollout batch. The tokens/s it reports is a lower bound, since runs are in eager mode by default.

## Routes

| Route | What runs | Our code |
| --- | --- | --- |
| `transformers` | vLLM's generic Transformers backend: transformers' own Mistral 4 code on vLLM kernels, attention sharded by vLLM's MLA fuser. Fails to load under tensor parallelism on vLLM 0.32.0: the Pixtral vision tower's attention is sharded while its forward keeps all 16 heads | none (one MLA switch) |
| `adapter` (default) | vLLM's native DeepSeek-V3 classes, the ones that serve the Mistral-native release, fed transformers names and config | ~100 lines in `plugin/` |
| `adapter_mha` | the adapter with plain attention instead of MLA (simpler, 25× the KV cache) | same |
| `transformers_pp` | the Transformers backend split into pipeline stages, so nothing is sharded: closest to transformers, slowest | none |

## Attention temperature: transformers and Mistral's own stack disagree

Mistral Small 4's native `params.json` sets YaRN `apply_scale: false`: no attention-temperature correction. Its HF
`config.json` sets `mscale: 1.0, mscale_all_dim: 1.0`, and transformers' Mistral 4 attention (`yarn_apply_mscale`,
v5.24.1) multiplies its softmax scale by mscale(128)² ≈ 2.21 whenever `mscale_all_dim` is set. vLLM's
Mistral-native path maps `apply_scale: false` to `attention_factor: 1.0` and skips the factor, and SGLang's
Mistral Small 4 support does the same. For Mistral Large 3, the same block served with the factor cost 4.6 points of
GSM8K in vLLM (PR #57563). Halo trains through transformers, and the project's eval (`ocr_eval/score.py`) runs
transformers too, so the two stay consistent with each other. Whether that is the temperature Mistral trained with is
what the `no_mscale` variants measure: a forward closer to the trained model should copy at least as well and give the
true transcriptions more likelihood. The adapter follows transformers (factor on), since it has to match the trainer.

Reading vLLM and transformers 5.24.1 turned up four places where a naive setup would serve wrong numbers, and the plugin handles them. Each one would show up as a parity or sync failure:
- **Rotary width.** transformers' Mistral 4 `rope_parameters` carries `partial_rotary_factor: 0.5`. vLLM's DeepSeek code would apply it on top of `qk_rope_head_dim` and rotate 32 of the 64 rotary dims.
- **The llama-4 scale's config key.** vLLM reads the scale from `llama_4_scaling`, while transformers stores it in `rope_parameters`.
- **MLA.** vLLM turns MLA on by `model_type` and doesn't list `mistral4`. Without MLA, the Transformers backend replicates attention on every GPU while vLLM's attention layer expects a quarter of the heads per GPU, a silent shape mismatch. The plugin turns MLA on for both MLA routes.
- **Expert banks.** transformers 5 stores the routed experts of each layer as two fused 3-D banks. vLLM's DeepSeek loader takes them one expert at a time, and that applies on every weight push too.

## Run

From the project folder, after `modal run modal_app.py::convert_weights`:

```bash
modal run modal_spike.py                         # reference + adapter, in parallel
modal run modal_spike.py --routes adapter,transformers_pp   # more routes; the reference log-probs are cached
modal run modal_spike.py --sync quick            # 8 sync cases instead of 23
modal run modal_spike.py --no-eager              # CUDA graphs: realistic tokens/s, slower start
SPIKE_GPU=H200:4 modal run modal_spike.py        # 4 GPUs per job instead of 8
modal run modal_spike.py --variants "" --reference-variants ""   # base forwards only, no A/B passes
modal run modal_spike.py --compare-only --run <run>              # re-judge a finished run from the Volume, CPU only
```

The run first does a one-minute CPU preflight in the vLLM image. It checks that the plugin loads, that the adapter and the disk weight-transfer backend import against this vLLM, and that this image's transformers reads our checkpoint config. If any check fails, no GPU job starts. Then it starts one 8× H100 job for the transformers reference and one per route, plus two small CPU jobs. Expect about 45–60 minutes and roughly $40–70 with the variants. Most of that is reading the 240 GB checkpoint into each job. A later run with the same probes and transformers variants reuses the reference. Each GPU job stops after 2 hours at most.

The vLLM jobs use Halo's own rollout image (`halo:vllm-0.32.0-1.3.0`, built from upstream `vllm/vllm-openai` with Halo's weight-sync patches), with Model Runner V2 and the Triton MoE backend, as Halo runs it. Two things to know about it:
- Modal's runtime can't run on that image's Python, so Modal gets a Python of its own in the image (`add_python`). vLLM runs in a child process on the image's own Python, with Halo's patches and our plugin on that process's path only.
- It ships its own transformers (5.19.0 per Halo's Dockerfile), which the `transformers` route runs. The reference runs the training image's transformers, so a version gap shows up in the comparison, as it would in training.

The report prints at the end and is saved to `results/spike-<run>.md`. Everything else, including raw log-probs, per-stage errors and timings, is on the Volume:
`modal volume get halo-runs spike/runs/<run> ./spike-run`. To re-judge offline, run
`python -m spike_online_rl.parity ./spike-run transformers,adapter`.

## Reading the verdict

- **GO** means:
  - the checkpoint loads;
  - the same top-1 token as transformers on ≥ 97% of the positions where transformers is sure;
  - mean |log-prob gap| ≤ 0.04 nats on the answers of the OCR and text turns, what RL scores (Halo measured vLLM
    against its trainer at 0.028–0.038 on sampled tokens of MoE models);
  - vLLM copies repeats wherever transformers does;
  - no extra gap past position 8192;
  - every weight update lands and restores.
  The gap on novel text and over all tokens is reported, not judged, for the reason above. For a dense model it
  would be tighter: Halo's own vLLM check measured 0.017–0.018 nats on Ministral 3.
- **GO, with warnings** means 90–97% agreement where transformers is sure, an answer gap between 0.04 and 0.08 nats,
  repeats that neither side copies (the model as both run it, which the variants then probe), or image probes that
  vLLM tokenized differently (those are compared on the text after the image only).
- **NO-GO** means the route fails at least one check. The error tail is in the report.

A GO does not yet mean online GRPO works in Halo, for three reasons:
- Halo's GRPO trainer is text-only in 1.3.0, and OCR rollouts need image rows.
- The `mistral4` refusal in Halo's rollout clients has to come off.
- The NCCL transport itself isn't exercised here.

A GO does unlock fast on-policy sampling from our own fine-tuned checkpoints right away. That's enough for iterated preference training: sample, rank by CER, then train SMPO/DPO, which already take image rows in Halo.

## Files

| Path | What it is |
| --- | --- |
| `../modal_spike.py` | The Modal jobs: `preflight`, `build_probes`, `reference`, `serve_route`, `compare`, and the entrypoint |
| `preflight.py` | CPU checks of the vLLM image before any GPU job |
| `routes.py` | The four routes |
| `probes.py` | Builds and tokenizes the probes once with Small 4's processor |
| `reference.py` | transformers log-probs (the trainer side), and its variants |
| `vllm_runner.py` | One route inside vLLM: load, parity, variants, weight sync, speed |
| `parity.py` | The comparison, the verdicts and the report |
| `plugin/vllm_mistral4_spike/` | vLLM plugin: the adapter class (`model.py`, `convert.py`), the disk weight-transfer backend (`disk_engine.py`), the MLA switch |
| `plugin/vllm_mistral4_spike-0.1.0.dist-info/` | The entry point that makes vLLM load the plugin in every process, with no install |
