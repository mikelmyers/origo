# Primordia Origo v0.1

**A from-scratch 1.34B / 311M-active Sparse Mixture-of-Experts language model trained on 112B non-synthetic human tokens for ~$975. Runs at up to 60 tok/s on pure CPU (`--dtype q8`, 1.3 GiB RAM) and 320 tok/s on a single RTX 4090 (CUDA Graph BF16, 2.51 GiB VRAM).**

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-myers092%2Forigo--v0.1-yellow.svg)](https://huggingface.co/myers092/origo-v0.1)
[![Technical Report](https://img.shields.io/badge/Paper-Technical_Report-teal.svg)](paper/ORIGO_V01_TECHNICAL_REPORT.md)

Origo v0.1 is the first full-scale proof run of the Primordia Gen 7 (`PrimeLM`) Sparse MoE family. It is released openly with BF16 weights, an injection-safe custom `65,536`-token tokenizer (`primetok-d0-64k`), a standalone pure-CPU inference & OpenAI-compatible serving runtime, a complete [Technical White Paper](paper/ORIGO_V01_TECHNICAL_REPORT.md), 9 reproducible scientific figures, and receipt-verified metrics ([`paper/data/metrics_bundle.json`](paper/data/metrics_bundle.json)).

---

## Run Origo v0.1 on Your CPU in 60 Seconds (Zero GPU Required)

```bash
# 1. Clone and install (Python >=3.10 + PyTorch; optional `fast-cpu` adds 60 tok/s Numba Q8_0 CPU backend)
git clone https://github.com/mikelmyers/origo.git && cd origo
pip install -e ".[fast,fast-cpu]"

# 2. Download BF16 weights (2.50 GiB) + tokenizer (2.2 MB) from Hugging Face
huggingface-cli download myers092/origo-v0.1 origo_v0.1_bf16.pt primetok-d0-64k.json --local-dir ./weights

# 3. Interactive chat on CPU — fast Q8_0 mode (~60 tok/s on 6-core Intel i5-8400, ~1.3 GiB RAM, ΔBPB = -0.00095 vs BF16)
origo-chat --weights ./weights/origo_v0.1_bf16.pt --tokenizer ./weights/primetok-d0-64k.json --device cpu --dtype q8

# Or zero-extra-dependency pure PyTorch BF16 (CPU or GPU — auto-uses CUDA Graphs on CUDA for ~320 tok/s on RTX 4090)
origo-chat --weights ./weights/origo_v0.1_bf16.pt --tokenizer ./weights/primetok-d0-64k.json --device auto --dtype bf16
```

Or launch a local **OpenAI-compatible `/v1/chat/completions` server** (with multi-turn prefix KV-cache reuse, automatic CUDA Graph decode on GPU, and `--dtype q8` on CPU):

```bash
origo-serve --weights ./weights/origo_v0.1_bf16.pt --tokenizer ./weights/primetok-d0-64k.json --host 127.0.0.1 --port 8090 --device cpu --dtype q8
```

---

## Architecture & Training Summary

![Origo v0.1 Architecture Overview](paper/figures/fig01_architecture_overview.png)

| Specification | Value |
| :--- | :--- |
| **Total / Inference-Active Parameters** | **1,339,411,712** stored (incl. MTP-1) / **311,269,376** active per token (`23.24%`) |
| **Backbone (`PrimeLM`)** | 16 layers (`d_model=1024`, `max_seq_len=4096`), `3:1` Hybrid Local Sliding-Window RoPE (`W=1024`) + Global NoPE, QK-Norm, GQA (`8Q/2KV`), `G1-head` sigmoid attention gating |
| **Sparse MoE Layers (Layers 1–15)** | **47 routed SwiGLU experts** (`k=7` active) + **1 shared expert** (`705` total routed experts), FP32 sigmoid router + bias load balancing (**0 / 705 idle** in training & eval) |
| **Tokenizer (`primetok-d0-64k`)** | Lossless byte-level BPE (`65,536` vocab, `1,280` injection-safe reserved IDs for chat, thinking, tools, records, vision patches, and sensors) |
| **Pretraining Corpus** | **112.0B packed** (`111.70B` valid human target tokens), **0.0% synthetic outside-LLM text**, `106,838` steps (`MuonAdamW` + WSD `rsqrt` cooldown, `8× H100`, `36.56 hr`, **\$877.53** active) |
| **Post-Training (`Stage A -> B -> C`)** | Cold-start SFT -> 3-phase Curriculum RLVR (`Dr. GRPO` + `DAPO` + Schulman $k_3$ KL anchor, deterministic CPU verifiers) -> 5.5-min Stage C RFT polish (`1× A100`, `26.6 hr`, **~\$40.00**) |
| **Pure-CPU Inference (`origo_v0.1_bf16.pt`)** | **2.50 GiB** RAM (`BF16` matrices + `FP32` routers/norms): **23.61 tok/s** decode (**24.48 tok/s** live chat) on AMD EPYC 7B13; **12.85 tok/s** on Windows desktop |

---

## Benchmark Highlights (`lm-eval 0.4.13` & External Peers)

Post-training improved **12 / 15** directly paired official `lm-eval 0.4.13` benchmarks over Raw Base `D0` with zero catastrophic forgetting (**19 / 19** held-out `dev_455` domains strictly `< 1.00 BPB`; micro BPB `0.74101 ± 0.01221`; **0.0%** first-token EOS across `1,359` evals):

| Benchmark | Raw Base `D0` | **`Origo v0.1` (Stage C RFT)** | Delta |
| :--- | :---: | :---: | :---: |
| **SciQ** (0-shot) | `89.00%` | **`89.70%`** | `+0.70` |
| **PIQA** (0-shot) | `69.75%` | **`70.24%`** | `+0.49` |
| **ARC-Easy** (0-shot) | `66.84%` | `66.41%` | `-0.43` |
| **BoolQ** (0-shot) | `58.96%` | **`60.34%`** | `+1.38` |
| **WinoGrande** (0-shot) | `54.62%` | **`55.25%`** | `+0.63` |
| **HellaSwag** (0-shot `acc_norm`) | `49.21%` | **`49.44%`** | `+0.23` |
| **LAMBADA OpenAI** (0-shot acc / PPL) | `46.15%` / `13.38` | **`46.54%` / `12.65`** | `+0.39` / `-0.73` |
| **TruthfulQA MC2** (0-shot) | `39.82%` | **`40.94%`** | `+1.12` |
| **OpenBookQA** (0-shot `acc_norm`) | `36.00%` | **`36.60%`** | `+0.60` |
| **ARC-Challenge** (0-shot `acc_norm`) | `35.84%` | `33.62%` | `-2.22` |
| **BBH** (3-shot, `n=5,761`) | `31.61%` | **`31.68%`** | `+0.07` |
| **MMLU** (5-shot letter A–D, `n=14,042`) | `23.73%` | **`27.52%`** | **`+3.79` (`7.3σ`)** |
| **MMLU-Pro** (5-shot, `n=1,000`) | `11.50%` | `10.90%` | `-0.60` |
| **GSM8K Raw 5-shot** (`n=150`, flex / strict) | `4.67%` / `4.00%` | **`13.33%` / `12.00%`** | **`+8.66` (`3×` strict)** |
| **GSM8K Full 0-shot Chat** (`n=1,319`) | — | **`15.85% ± 1.01%`** (`209 / 1,319`) | **`3.39×` raw base** |
| **HumanEval** (0-shot `pass@1`, `n=164`) | `0.00%` | **`8.54%`** (`14 / 164`) | **`+8.54`** |

![External Peer Comparison](paper/figures/fig09_external_peer_comparison.png)

At `112B` tokens and `311M` active parameters, `Origo v0.1` outperforms `Pythia-410M`, `Mamba-370M`, `MobiLlama-0.5B/1B`, `TinyLlama-1.1B`, and `OLMo-1B` on science/ARC (`2.7×–27×` fewer tokens), doubles `SmolLM2-360M-Inst` (`4T` tokens) on `GSM8K`, and matches `H2O-Danube3-500M` (`4T` tokens) on `MMLU` and `GSM8K`.

---

## Honest Limitations (Why `v0.1` Is a Research Root, Not a Finished Agent)

- **Scale gap vs. 9T–18T industrial SLMs:** Heavily overtrained or frontier-distilled models (`Qwen2.5-0.5B-Inst` at `18T` tokens, `Llama-3.2-1B-Inst` at `9T` distilled from 8B/70B) lead `Origo v0.1` substantially on raw MMLU, GSM8K, and HumanEval.
- **Multi-turn tool-calling (`origo-gate-v1`):** Scored **1 / 18** (`DP-01` pass) with **0 safety red flags** on Primordia's frozen multi-turn production seat exam, diagnosing tool-mode lock-in on prose prompts, cross-tool schema bleed under `additionalProperties: false`, and missing multi-turn tool-repair training (the main targets for **`Origo v0.2`**).
- **Reproducing `lm-eval 0.4.13`:** All 15 paired tasks ran via standard `lm-eval 0.4.13` (13 full test sets, plus bounded `n=150` GSM8K raw and `n=1,000` MMLU-Pro alongside full `n=1,319` GSM8K chat). Always prepend `<|doc_start|>` (BOS ID `2`) when evaluating `PrimeLM` outside this runtime.
- **Small-model reasoning limits:** Occasional multi-step arithmetic slips, ungrounded parameter invention on under-specified physics prompts (vs. clean abstention on grounded `<|record_start|>` passages), and rare orphan `<|think_end|>` tags.

See the full [Technical White Paper (`paper/ORIGO_V01_TECHNICAL_REPORT.md`)](paper/ORIGO_V01_TECHNICAL_REPORT.md) for all 9 figures, full 19-domain BPB tables, RLVR Phase 2 rollback forensics, and verbatim qualitative traces.

---

## Repository Layout & Verification

```text
├── src/primelm/       # PrimeLM Sparse MoE architecture & rung configs
├── src/primetok/      # Injection-safe byte-level BPE tokenizer & reserved specials
├── src/primepost/     # Chat formatter, OpenAI-compatible CPU server & interactive CLI
├── paper/             # Technical white paper, metrics_bundle.json, 9 PNG/SVG figures & generator
├── tests/             # Standalone forward, KV-cache truncate, parser & tool smoke tests
├── SHA256SUMS.txt     # Verified checksums for origo_v0.1_bf16.pt & primetok-d0-64k.json
└── LICENSE            # Apache-2.0
```

Run tests:
```bash
pytest -q
```

---

## Citation

```bibtex
@techreport{primordia2026origov01,
  title  = {Primordia Origo v0.1: A From-Scratch 1.34B / 311M-Active Sparse Mixture-of-Experts Root Model Trained Under \$1,000},
  author = {Primordia Systems},
  year   = {2026},
  month  = {December},
  note   = {Gen 7 PrimeLM Rung D0 Technical Report}
}
```
