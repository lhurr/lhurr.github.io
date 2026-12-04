---
title: Dynamic Multi-LoRA Serving
tags:
  - ml
  - llm
  - inference
  - systems
  - lora
---

## Glossary

| Term | Meaning |
|---|---|
| **Target modules** | Which linear layers get an adapter. `attn-only` covers the 4 attention projections (`q, k, v, o`). `all-linear` covers all 7 (attention plus the MLP's `gate, up, down`). |
| **Merged vs unmerged** | Merged folds the adapter into the base weights ahead of time, so there is no extra compute, but the GPU can only serve that 1 adapter. Unmerged leaves the base weights untouched, so 1 GPU can serve many adapters at once. |
| **Heterogeneous batching** | Running 1 GPU batch where each request uses a different adapter. Engines use segmented kernels (Punica in vLLM, `triton` and `csgmv` in SGLang) to compute every adapter in 1 launch. |
| **Zipf / uniform / round-robin** | How traffic spreads across adapters. Zipf is skewed, so a few popular adapters get most requests (a higher $\alpha$ means more skew). Uniform picks every adapter equally often. Round-robin cycles through all adapters in order, the worst case for any cache. |

## Motivation

Say you fine-tune 1 base model for 100 customers or tasks with LoRA.
The naive way to serve them is 1 GPU replica per fine-tuned model, which means paying for 100 copies of the same 16 GB of base weights.
The alternative is dynamic multi-LoRA serving: keep 1 copy of the base model on the GPU and apply each request's small adapter on the fly, so 1 batch can contain requests for many different adapters.

In this blog, we compare 4 setups to see how well this works in practice:

1. **vLLM** with its Punica-style LoRA kernels
2. **SGLang**, with both its `triton` and `csgmv` LoRA backends
3. **Naive Hugging Face PEFT**, a server that groups requests by adapter and switches adapters between sub-batches
4. **Merged single adapter**, where the adapter is folded into the base weights, as the zero-overhead upper bound

Most experiments use Llama-3.1-8B-Instruct, with scaling runs on Qwen3-8B, Qwen3-14B and Qwen3-32B-FP8.
Every number is the median of 3 runs (20 trials for the load-latency tests).

### Key takeaways

1. **A single GPU can serve many fine-tuned versions of a model at once.**
   With 64 different adapters in the same batch, SGLang keeps 98% of its speed.
   A naive server that handles 1 adapter at a time drops to about 3% of its speed.
2. **GPU space for adapters runs out long before GPU compute does.**
   With 100 adapters sharing 8 spots on the GPU, the slowest requests wait about 20 s for a spot to free up, even though the GPU itself is far from busy.
   When a few adapters get most of the traffic, about 7× more requests finish on time.
3. **Sending a request to the wrong adapter is often worse than using none.**
   Text-to-SQL accuracy drops from 62% with the right adapter to 11.5% with the Legal adapter, well below the 44% the base model scores on its own.

## Setup

All timing runs used a single idle H100 GPU (80 GB), with plenty of host RAM and a local disk.
vLLM and SGLang ran with the same settings: bf16, 4,096 max context, 90% GPU memory utilisation, same tokenizer, and prefix/radix caching off (turned on separately in the ablations).
Every run used the same streaming async client and discarded a warmup period before measuring.

We trained 13 real bf16 adapters over 6 domains (Medical, Legal, Finance, Text-to-SQL, Math, Customer Support) across `r = 8, 16, 64` and both target-module settings.
The file sizes match the theoretical bf16 sizes within 1.1%:

| Adapter | Trainable params | Measured size | Theoretical bf16 |
|---|---:|---:|---:|
| `r=8`, `attn-only` | 6.8M | 13.7 MB | 13.6 MB |
| `r=16`, `attn-only` | 13.6M | 27.3 MB | 27.0 MB |
| `r=8`, `all-linear` | 21.0M | 42.0 MB | 42.0 MB |
| `r=16`, `all-linear` | 41.9M | 84.0 MB | 84.0 MB |
| `r=64`, `attn-only` | 54.5M | 109.1 MB | 109.0 MB |
| `r=64`, `all-linear` | 167.8M | 335.6 MB | 336.0 MB |

For the scale tests (up to 1,000 adapters) we generated 1,192 synthetic adapters with random weights of the same shapes.

Before timing anything, we checked that the engines produce the right outputs.
We compared greedy 64-token generations from vLLM, SGLang `triton` and SGLang `csgmv` against `transformers + PEFT` on 20 prompts for 3 adapters.
Text-to-SQL matched 100% verbatim everywhere.
Math and Customer Support matched 85-95% over the first 16 tokens and 65-75% through token 64, with the late differences coming from bf16 accumulation order.
SGLang's 2 backends matched each other on all 60 prompts.

## Cost of a single adapter

This section measures what LoRA costs when only 1 adapter is in play, using `512` input and `128` output tokens.

### Turning LoRA on with no adapter

| System | KV cache | c=1 (tok/s) | c=64 (tok/s) | c=256 (tok/s) | vs base at c=256 |
|---|---:|---:|---:|---:|---:|
| vLLM base (LoRA off) | 420K tokens | 148.0 | 4,363 | 6,319 | - |
| vLLM merged `r=16` | 420K tokens | 148.1 | 4,387 | 6,352 | +0.5% |
| vLLM LoRA on, no adapter (8 slots, r=64) | 398K (-5.4%) | 147.1 | 4,373 | 6,308 | -0.2% |
| SGLang base (LoRA off) | 455K tokens | 144.6 | 4,123 | 5,738 | - |
| SGLang LoRA on, no adapter (8 slots, r=64) | 435K (-4.5%) | 133.0 | 3,694 | 5,130 | -10.6% |

Enabling LoRA support costs vLLM 0.2% when requests hit the base model.
SGLang pays 10.6%, because its LoRA wrappers change the execution graph even for batches with no adapter.
Both lose about 5% of KV cache to the reserved adapter slots.

### By rank and target modules (c=64)

| System | Target modules | r=8 | r=16 | r=64 |
|---|---|---:|---:|---:|
| vLLM | `attn-only` | 3,517 (-19.4%) | 3,588 (-17.8%) | 3,259 (-25.3%) |
| vLLM | `all-linear` | 3,523 (-19.3%) | 3,589 (-17.8%) | 3,248 (-25.6%) |
| SGLang `csgmv` | `attn-only` | 3,767 (-8.6%) | 3,733 (-9.5%) | 3,468 (-15.9%) |
| SGLang `csgmv` | `all-linear` | 3,202 (-22.3%) | 3,178 (-22.9%) | 2,682 (-34.9%) |
| SGLang `triton` | `attn-only` | 3,591 (-12.9%) | 3,571 (-13.4%) | 2,816 (-31.7%) |
| SGLang `triton` | `all-linear` | 2,910 (-29.4%) | 2,885 (-30.0%) | 1,647 (-60.0%) |

*Throughput in tok/s, with the drop vs each engine's own base model in brackets.*

### Across concurrency (`r=16 all-linear`)

| System | c=1 | c=8 | c=32 | c=64 | c=128 | c=256 |
|---|---:|---:|---:|---:|---:|---:|
| vLLM merged (upper bound) | 148.1 | 1,056 | 3,049 | 4,387 | 5,579 | 6,352 |
| vLLM base | 148.0 | 1,056 | 3,052 | 4,363 | 5,563 | 6,319 |
| SGLang base | 144.6 | 1,011 | 2,893 | 4,123 | 5,091 | 5,738 |
| vLLM LoRA | 110.3 | 835 | 2,467 | 3,589 | 4,391 | 5,163 |
| SGLang `csgmv` LoRA | 102.8 | 730 | 2,164 | 3,178 | 4,084 | 4,606 |
| SGLang `triton` LoRA | 103.7 | 726 | 2,033 | 2,885 | 3,623 | 4,021 |

There are 4 takeaways here:

1. **`r=8` and `r=16` run at the same speed everywhere.**
   H100 Tensor Core instructions work on tiles at least 16 wide, so rank 8 gets padded to 16 in hardware anyway.
   Only `r=64` adds real compute.
2. **vLLM runs `attn-only` and `all-linear` at the same speed.**
   Both run at about `3,588 tok/s`, because vLLM wraps all 7 linear layers at startup and runs the LoRA path even when the MLP slots are empty.
   SGLang only wraps what the adapter targets, so `attn-only` is 17-29% faster there.
3. **SGLang `triton` loses 60% of throughput at `r=64 all-linear`.**
   The wide MLP layers (`4096 × 14336`) leave its kernel with low GPU occupancy.
   `csgmv` chunks the work into fixed-size tiles and gets most of that back (`2,682` vs `1,647 tok/s`).
4. **A single `r=16` adapter costs roughly 10-30% of throughput**, depending on the engine and target modules.
   If you only ever serve 1 adapter per replica, merge it.

## Mixing many adapters in a batch

To isolate the batching cost from swapping cost, we pre-allocated 64 GPU slots so every adapter stayed on the GPU, held concurrency at 64, and spread requests uniformly over `k = 1` to `64` distinct `r=16 all-linear` adapters.

![[images/multi-lora-hetero-batching.png]]
*Throughput at concurrency 64 as the number of distinct adapters in the batch grows. All adapters stay resident in 64 GPU slots, so this measures kernel cost only.*

| System | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 | k=1 → 64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SGLang `csgmv` | 3,173 | 3,110 | 3,116 | 3,165 | 3,119 | 3,166 | 3,117 | -1.8% |
| SGLang `triton` | 2,881 | 2,843 | 2,878 | 2,836 | 2,837 | 2,812 | 2,818 | -2.2% |
| vLLM | 2,798 | 2,768 | 2,710 | 2,571 | 2,335 | 2,064 | 1,848 | -34.0% |
| HF PEFT naive | 1,051 | 584 | 311 | 162 | 84 | 52 | 34 | -96.7% |

**Naive PEFT** falls off roughly as $1/k$.
Each adapter group gets its own forward pass, so with `k` groups the GPU streams all 16 GB of base weights `k` times per decode step while each sub-batch shrinks to `64 / k` requests.
Decode is already [[Prefill and Decode#Decode|memory-bandwidth-bound]], so reading the weights `k` times costs close to `k` times as much.
At `k=64` it is 90.6× slower than SGLang `csgmv`.

**SGLang** barely moves.
`csgmv` keeps the same chunked segmented layout no matter how many adapters are in the batch and stays within 1.8% of its single-adapter speed.

**vLLM** declines steadily, losing 34% by `k=64`, where SGLang `csgmv` is 68.7% faster.
(vLLM's `k=1` number here is lower than the `3,589` from the single-adapter section because this run reserves 64 slots, and vLLM gets slower as the slot count grows, which shows up again in the memory section below.)

To see where the time goes, we profiled vLLM at `k=16`:

| Kernel category | GPU time | Share |
|---|---:|---:|
| Base GEMMs (cuBLAS / CUTLASS) | 164.2 ms | 47.5% |
| LoRA kernels (`_lora_expand` + `_lora_shrink`) | 145.4 ms | 42.1% |
| Norm / activation / elementwise | 21.7 ms | 6.3% |
| Attention (FlashAttention 3) | 14.2 ms | 4.1% |

| Top kernels | Category | Launches | GPU time |
|---|---|---:|---:|
| `_lora_expand_kernel` (`(xA)B` add) | LoRA | 2,210 | 104.0 ms |
| `nvjet_tst_256x152_64x4` (prefill GEMM) | Base GEMM | 64 | 45.3 ms |
| `_lora_shrink_kernel` (`xA`) | LoRA | 2,193 | 41.3 ms |
| `nvjet_tst_128x32_64x10` (decode GEMM) | Base GEMM | 480 | 41.2 ms |
| `nvjet_tst_128x256_64x4` (prefill GEMM) | Base GEMM | 64 | 24.4 ms |

At 16 adapters, vLLM's LoRA kernels already take 42.1% of GPU time, almost as much as every base matmul combined.
The expand kernel takes 2.5× longer than shrink because it reads the wider `B` matrices and accumulates into the full hidden and MLP activations.
By `k=64` the active adapters add up to `5.4 GB`, far more than fits in the GPU's on-chip cache, and each adapter averages 1 token per decode step, so each kernel block does very little useful work per byte it loads.

**Intuition:** the LoRA term is a tiny matmul, but in a mixed batch it turns into many tiny matmuls, each reading its own weights from GPU memory.
How well an engine tiles that work matters more than the FLOPs.

## Mixed ranks in a batch

Real adapter catalogs mix ranks, so we tested whether a single `r=64` adapter slows down the `r=8` adapters on the same server.
We set `max_lora_rank = 64` with 32 slots and concurrency 64, then compared 4 pools of 32 adapters each.

![[images/multi-lora-mixed-rank.png]]
*Throughput for 4 rank pools on a server configured with `max_lora_rank = 64`.*

vLLM runs every pool at about `1,390 tok/s`.
Once `max_lora_rank` is 64, vLLM pads every adapter's GPU buffer and kernel tile to rank 64, so `r=8` adapters cost exactly as much as `r=64` ones.
SGLang passes each adapter's real rank to its kernels.
Adding 1 `r=64` adapter to 31 `r=8` adapters changes nothing (`2,951` vs `2,984 tok/s`), and the mixed pool lands between the extremes at `2,822 tok/s`, about 2× vLLM.

On vLLM, keep high-rank adapters on separate replicas.
Otherwise a single `r=64` adapter forces every adapter on that replica to run at rank 64.

## GPU adapter slots vs KV cache

Reserving more GPU adapter slots means fewer swaps, but every slot takes GPU memory away from the [[Inference Optimizations#KV cache|KV cache]].
We swept 1 to 64 slots at max rank 16 and 64 with a long-context workload (`2,048` input, `256` output, concurrency `128`), which needs about 295K KV tokens in flight.

![[images/multi-lora-slots-vs-kv.png]]
*Left: KV cache capacity left after reserving adapter slots. Right: throughput on the long-context workload. Dotted lines are max rank 64.*

| System and max rank | Metric | 1 slot | 8 slots | 32 slots | 64 slots | 1 → 64 |
|---|---|---:|---:|---:|---:|---:|
| vLLM `r=16` | KV capacity | 420K | 415K | 398K | 375K | -10.6% (-5.7 GB) |
| vLLM `r=16` | tok/s | 2,447 | 2,399 | 2,199 | 1,913 | -21.8% |
| vLLM `r=64` | KV capacity | 418K | 398K | 330K | 240K | -42.5% (-22.7 GB) |
| vLLM `r=64` | tok/s | 2,304 | 2,241 | 1,977 | 1,310 | -43.1% |
| SGLang `triton` `r=16` | KV capacity | 454K | 450K | 435K | 414K | -8.8% (-5.1 GB) |
| SGLang `triton` `r=16` | tok/s | 2,167 | 2,155 | 2,173 | 2,172 | +0.2% |
| SGLang `triton` `r=64` | KV capacity | 453K | 435K | 373K | 291K | -35.7% (-20.7 GB) |
| SGLang `triton` `r=64` | tok/s | 1,249 | 1,253 | 1,253 | 1,202 | -3.8% |

On Llama-3.1-8B in bf16, the KV cache costs 128 KB per token, and 1 `r=64 all-linear` slot costs about 336 MB, which is the same memory as roughly 2,600 tokens of KV.
Reserving 64 of those slots takes 21-23 GB and cuts KV capacity by 36-43%.

vLLM slows down for 2 reasons.
At 64 `r=64` slots its KV capacity drops to 240K tokens, below the 295K the workload needs, so requests get paused.
On top of that, vLLM gets slower with more slots even when KV fits: at `r=16` it loses 21.8% going from 1 to 64 slots with plenty of KV to spare.
SGLang's throughput stays flat with slot count until KV runs out.

Both engines use statically partitioned slot pools, each slot sized for the max rank.
If most of your adapters are `r=8` and a few are `r=64`, up to 87.5% of the reserved adapter memory sits empty.
S-LoRA avoids this by putting adapter weights and KV blocks in a single paged memory pool, which costs some extra indexing but gives the KV cache whatever the adapters aren't using.

## Cold starts and tiered loading

When a request needs an adapter that isn't on the GPU, it pays for every storage tier between where the adapter lives and the GPU slot:

```mermaid
flowchart LR
    H["Remote storage<br/>(Hugging Face Hub)"] --> D["Local disk"]
    D --> R["Host RAM<br/>(CPU adapter cache)"]
    R --> G["GPU slot"]
    G --> B["Mixed batch<br/>prefill + decode"]
```

We timed each hop over 20 trials for all 6 adapter sizes.

![[images/multi-lora-cold-start.png]]
*Time per tier for an 84 MB `r=16 all-linear` adapter. Log scale, so each gridline is 10×.*

| Adapter | Size | Cold disk → RAM | Warm cache → RAM | RAM → GPU (pageable) | RAM → GPU (pinned) |
|---|---:|---:|---:|---:|---:|
| `r=8` attn | 13.7 MB | 41.6 ms | 5.1 ms | 5.1 ms | 1.5 ms |
| `r=16` attn | 27.3 MB | 124.3 ms | 12.4 ms | 6.5 ms | 1.6 ms |
| `r=8` all | 42.0 MB | 133.9 ms | 18.2 ms | 10.9 ms | 2.6 ms |
| `r=16` all | 84.0 MB | 316.3 ms | 27.3 ms | 16.7 ms | 4.0 ms |
| `r=64` attn | 109.1 MB | 342.1 ms | 22.2 ms | 18.2 ms | 4.5 ms |
| `r=64` all | 335.6 MB | 686.7 ms | 65.5 ms | 64.6 ms | 13.1 ms |

For the 84 MB adapter, copying from pinned RAM to the GPU takes `4.0 ms`.
Pageable memory is 4.1× slower (`16.7 ms`), because CUDA has to copy it through a pinned buffer first.
Cold disk reads take `316 ms`, 78× longer than the pinned copy, and a warm OS page cache brings that down to `27 ms`.
Downloading a 13.7 MB adapter from the Hugging Face Hub took a median of `699 ms` (range `390-1,074 ms`) before any local loading started.

Inside the engines, we compared time to first token with the adapter already on the GPU versus waiting in the CPU cache:

| Adapter | vLLM TTFT (on GPU / in CPU cache) | SGLang TTFT (on GPU / in CPU cache) |
|---|---:|---:|
| `r=8` attn | 21 / 29 ms | 40 / 46 ms |
| `r=16` all | 21 / 34 ms | 40 / 56 ms |
| `r=64` all | 21 / 37 ms | 40 / 89 ms |

A GPU slot miss costs 13 ms on vLLM and 16 ms on SGLang for the 84 MB adapter.
As long as the adapter is already in host RAM, a slot miss is cheap.
A cold disk read costs roughly 20× more.

## Multi-tenant traffic

Closed-loop benchmarks find peak throughput, but production traffic arrives at its own rate whether the server is ready or not.
So we sent Poisson request streams (`512` in, `128` out) at pools of `N = 10`, `100` and `1,000` `r=16` adapters sharing **8 GPU slots**, sweeping from 4 to 28 req/s over 4 popularity patterns:

- **Zipf(1.5):** strongly skewed, a few hot adapters get most of the traffic
- **Zipf(1.0):** moderately skewed
- **Uniform:** every adapter equally likely
- **Round-robin:** cycle through every adapter in order, the worst case for any cache

Goodput counts requests that meet both `TTFT <= 1.0 s` and `TPOT <= 50 ms`.

![[images/multi-lora-traffic.png]]
*SGLang `csgmv` with 100 adapters sharing 8 GPU slots. The dotted line on the left is perfect goodput; the one on the right is the 1 s TTFT SLO.*

| Pattern | Offered RPS | vLLM goodput | vLLM p99 TTFT | vLLM p99 TPOT | SGLang `csgmv` goodput | SGLang p99 TTFT | SGLang p99 TPOT |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Zipf(1.5)` | 4 | 3.78 | 0.36 s | 13.9 ms | 3.78 | 0.11 s | 12.5 ms |
| `Zipf(1.5)` | 16 | 9.45 | 13.57 s | 24.8 ms | 9.80 | 6.82 s | 18.9 ms |
| `Zipf(1.5)` | 28 | 13.95 | 33.93 s | 36.0 ms | 14.55 | 27.45 s | 31.7 ms |
| `Zipf(1.0)` | 4 | 3.70 | 1.00 s | 14.9 ms | 3.75 | 0.67 s | 12.4 ms |
| `Zipf(1.0)` | 16 | 4.06 | 20.07 s | 21.7 ms | 4.13 | 15.80 s | 17.1 ms |
| `Zipf(1.0)` | 28 | 6.30 | 38.50 s | 32.6 ms | 6.46 | 32.00 s | 28.2 ms |
| `Uniform` | 4 | 3.47 | 1.39 s | 15.2 ms | 3.72 | 1.01 s | 12.4 ms |
| `Uniform` | 16 | 1.31 | 21.29 s | 18.3 ms | 1.38 | 18.85 s | 16.1 ms |
| `Uniform` | 28 | 1.94 | 34.01 s | 22.2 ms | 1.86 | 31.52 s | 21.9 ms |
| `Round-robin` | 8 | 0.49 | 21.54 s | 14.8 ms | 0.55 | 20.72 s | 13.1 ms |
| `Round-robin` | 24 | 1.06 | 31.31 s | 18.7 ms | 1.08 | 31.15 s | 18.6 ms |

*Goodput in req/s. The full sweep covers every 4 req/s step; only the low, middle and high points are shown here.*

Under uniform traffic at 16 req/s, p99 TPOT is only `16-18 ms`, a third of the 50 ms budget, so the GPU has plenty of compute left.
Even so, p99 TTFT reaches `19-21 s`.

The cause is slot turnover.
Each 128-token request takes about `1.6 s` to finish, so an 8-slot pool can bring in at most about 5 new adapters per second.
A request for a 9th adapter sits in the admission queue until 1 of the 8 active adapters has no requests left and its slot frees up.
Under `Zipf(1.5)`, the top 8 adapters get roughly 80% of the traffic, so most requests land on an adapter that is already loaded, and goodput is 7.1× higher than uniform (`9.80` vs `1.38 req/s`).

SGLang `csgmv` beats vLLM at every load point.
Its decode is about 20% faster, so slots drain sooner, which halves `Zipf(1.5)` p99 TTFT at 16 req/s (`6.82 s` vs `13.57 s`).

### Pool size and CPU cache size

| Pool and CPU cache | System | 8 req/s (goodput / p99 TTFT) | 16 req/s (goodput / p99 TTFT) |
|---|---|---:|---:|
| `N=10`, CPU=16 | SGLang `csgmv` | 7.44 / 0.10 s | 13.95 / 1.75 s |
| `N=10`, CPU=16 | vLLM | 7.42 / 0.28 s | 13.23 / 3.28 s |
| `N=100`, CPU=16 | vLLM | 2.37 / 7.84 s | 3.94 / 21.27 s |
| `N=100`, CPU=100 | vLLM | 2.71 / 6.26 s | 4.06 / 20.07 s |
| `N=1000`, CPU=64 | vLLM | 1.02 / 14.85 s | 1.10 / 39.42 s |
| `N=1000`, CPU=1000 | vLLM | 1.12 / 10.54 s | 1.25 / 34.41 s |
| `N=1000`, CPU=1000 | SGLang `csgmv` | 1.30 / 8.09 s | 1.35 / 26.46 s |

*All runs use `Zipf(1.0)` and 8 GPU slots.*

Shrinking the pool from 100 to 10 adapters takes goodput at 16 req/s from about 4 to about 14 req/s.
A bigger CPU cache helps less, because once adapters are in RAM the 8 GPU slots are still the bottleneck.

The 2 engines also manage host RAM differently.
vLLM has a 3-tier cache that evicts unused adapters from RAM back to disk when `N` exceeds the CPU cache size.
SGLang needs host-RAM capacity of at least `N` and keeps every registered adapter in RAM until you explicitly unload it.

## Ablations

Each row changes 1 setting on the `N = 100`, `Zipf(1.0)`, `16 req/s` workload.
Overlap loading is the exception: it was tested on a high-churn round-robin setup with 4 GPU slots and 8 adapters, the most SGLang allows with its pinned-memory limit of 2× the GPU slots.

| Setting changed | Throughput | Change | p99 TTFT | Change | Why |
|---|---:|---:|---:|---:|---|
| vLLM: CUDA graphs on (vs eager) | 681 → 1,372 | +101.6% | 58.7 → 17.8 s | -69.7% | Removes CPU kernel-launch overhead on every decode step |
| vLLM: CPU cache 100 (vs 8) | 1,247 → 1,380 | +10.7% | 21.3 → 17.5 s | -17.7% | Tail adapters no longer reload from disk |
| vLLM: prefix caching on | 1,372 → 1,438 | +4.8% | 17.8 → 15.0 s | -15.4% | Reuses KV for repeated prompts on the same adapter |
| SGLang: `csgmv` (vs `triton`) | 1,408 → 1,444 | +2.6% | 16.7 → 15.1 s | -10.0% | Better GPU occupancy on mixed batches |
| SGLang `csgmv`: chunk 128 (vs 16) | 1,444 → 1,418 | -1.8% | 15.1 → 15.6 s | +3.7% | Bigger chunks waste padding when adapters have few tokens |
| SGLang: radix cache on | 1,444 → 1,441 | -0.2% | 15.1 → 14.2 s | -6.0% | Reuses prompt prefixes, keyed by adapter |
| SGLang: LRU eviction (vs FIFO, 4 slots) | 1,062 → 1,078 | +1.5% | 28.9 → 29.3 s | +1.7% | Slightly better slot reuse, goodput 1.36 → 1.49 req/s |
| SGLang: overlap loading (4 slots, RR) | 1,240 → 1,239 | -0.1% | 33.0 → 33.1 s | +0.2% | Hiding a 4 ms copy doesn't matter in a 33 s queue |
| SGLang: pin top-4 adapters (of 8 slots) | 1,447 → 1,174 | -18.9% | 15.0 → 23.2 s | +54.4% | See below |

*Throughput in tok/s.*

CUDA graphs are the biggest single win: turning them off halves throughput and more than triples p99 TTFT.
Overlap loading does nothing here, which fits the cold-start numbers: the RAM-to-GPU copy is 4 ms, and the queue for a slot is 33 s.

Both engines key their prefix/radix caches on `(adapter_id, prompt_tokens)`, so the same prompt routed to 2 different adapters never shares KV.
That is the correct behaviour, since the adapter changes the keys and values, but it means [[Inference Optimizations#Prefix caching|prefix caching]] helps less as traffic spreads across more adapters.

### Pinning hot adapters

Pinning locks selected adapters into GPU slots so they are never evicted.
We pinned the 4 most popular adapters out of 8 slots.

![[images/multi-lora-pinning.png]]
*p99 TTFT for the 4 hottest adapters and the remaining 96, with and without pinning (SGLang `csgmv`, N=100, 8 slots, Zipf(1.0), 16 req/s).*

| Adapter group | Unpinned p50 | Pinned p50 | Unpinned p99 | Pinned p99 | p99 change |
|---|---:|---:|---:|---:|---:|
| Hot top-4 | 0.05 s | 0.04 s | 12.25 s | 0.22 s | -98.2% (56× faster) |
| Cold 96 | 7.12 s | 11.61 s | 15.21 s | 23.32 s | +53.3% |

The hot adapters go from a 12 s tail to 0.22 s.
The other 96 adapters now compete for 4 dynamic slots instead of 8, so their p99 gets 53% worse and total throughput drops 18.9%.
Pinning makes sense for a few tenants with strict SLAs, as long as the other tenants can absorb a slower tail.

## Quality and routing

All the systems numbers assume each request reaches the right adapter.
To see what that is worth, we evaluated the base model and all 6 real adapters live through vLLM on 200 held-out examples per domain, routing every domain's prompts through every adapter.

![[images/multi-lora-routing-matrix.png]]
*Each cell shows the score when that domain's prompts (column) go to that adapter (row). Colour is the change vs the base model.*

| Routed to | Medical (ROUGE-L) | Legal (Acc) | Finance (ROUGE-L) | Text-to-SQL (Exact) | Math (GSM8K) | Support (Intent Acc) |
|---|---:|---:|---:|---:|---:|---:|
| Base model | 29.5 | 62.5 | 17.7 | 44.0 | 82.0 | 1.5 |
| Medical LoRA | **42.5** | 43.0 | 25.3 | 52.0 | 48.0 | 0.5 |
| Legal LoRA | 19.4 | **68.5** | 11.8 | 11.5 | 81.0 | 6.5 |
| Finance LoRA | 37.4 | 49.0 | **32.8** | 39.5 | 60.5 | 1.0 |
| Text-to-SQL LoRA | 31.3 | 53.5 | 17.4 | **62.0** | 81.5 | 0.5 |
| Math LoRA | 35.9 | 50.0 | 19.1 | 27.0 | **78.0** | 0.0 |
| Support LoRA | 25.6 | 20.5 | 18.4 | 27.5 | 70.5 | **96.5** |

The matched adapter beats the base model on 5 of 6 domains, by +6.0 (Legal) up to +95.0 (Support intent accuracy).
Math is the exception: 1 epoch of light SFT on 4,000 examples scored 4 points below Llama-3.1-8B-Instruct's own math tuning.

Misrouting often scores well below the base model:

- Text-to-SQL prompts on the Legal adapter: 62.0% → 11.5%
- Legal prompts on the Support adapter: 68.5% → 20.5%
- Math prompts on the Medical adapter: 78.0% → 48.0%

Across the 30 misrouted cells, 22 score below the base model.
So the router or request metadata that picks the adapter needs the same care as the serving engine.

## Larger models

We reran the single-adapter (`c=64`) and multi-tenant (`N=100`, 8 slots, `Zipf(1.0)`, 8 req/s) vLLM tests on Qwen3 models, each on a single H100.

| Model | `r=16` adapter size | Base KV capacity | Base c=64 | Single LoRA c=64 | Zipf(1.0) @ 8 req/s (goodput / p99 TTFT) |
|---|---:|---:|---:|---:|---:|
| Llama-3.1-8B (bf16) | 84.0 MB | 420K tokens | 4,363 tok/s | 3,589 (-17.8%) | 2.71 req/s / 6.26 s |
| Qwen3-8B (bf16) | 87.4 MB | 365K tokens | 4,247 tok/s | 3,408 (-19.8%) | 2.61 req/s / 6.91 s |
| Qwen3-14B (bf16) | 128.5 MB | 248K tokens | 2,514 tok/s | 2,137 (-15.0%) | 2.33 req/s / 16.86 s |
| Qwen3-32B-FP8 | 268.6 MB | 137K tokens | 1,494 tok/s | 1,244 (-16.7%) | 1.22 req/s / 44.12 s |

Qwen3-8B behaves almost exactly like Llama-3.1-8B, so the 8B results aren't specific to a single model family.
Single-adapter overhead stays in the 15-20% range from 8B to 32B, since the base FLOPs and the LoRA projection sizes grow together.

The multi-tenant numbers get much worse with size.
At 32B-FP8, goodput is 2.2× lower and p99 TTFT is 7× higher (`44.1 s` vs `6.3 s`) than at 8B.
Slower decode means each request holds its adapter slot longer, so the same 8-slot pool turns over more slowly, which is the same slot bottleneck from the multi-tenant section.

## Production recommendations

1. **Pick the engine by adapter mix.**
   SGLang `csgmv` if batches regularly mix 8+ adapters, the catalog has mixed ranks, or multi-tenant tail TTFT is the main constraint.
   vLLM if most traffic hits the base model (0.2% idle LoRA tax vs 10.6%), each replica serves 1-4 adapters, or the catalog is bigger than host RAM and needs automatic disk-to-RAM eviction.
   Avoid SGLang `triton` for `r=64`.
2. **Train at `r=16` instead of `r=8`.**
   On an H100, `r=8` buys no speed.
   On vLLM, put `r=64` adapters on their own replicas so they don't set `max_lora_rank` for everyone.
3. **Size GPU slots to the number of active adapters.**
   For 100 skewed `r=16` adapters, 16-32 slots cost only 1.3-2.7 GB of GPU memory, which barely touches the KV cache.
   For uniform traffic over many adapters, more slots won't fix it; route by adapter at the load balancer so each replica sees a smaller active set (`N=10` held 14 req/s of goodput vs 4 req/s for `N=100`).
4. **Keep adapters in pinned host RAM.**
   100 `r=16` adapters take 8.4 GB of RAM and avoid 300+ ms disk stalls.
   A slot miss from RAM costs about 13-16 ms of TTFT.
5. **Pin sparingly.**
   Use it only for strict-SLA tenants, and keep pinned slots at or below half the pool so cold adapters still get through.
6. **Never turn off CUDA graphs** for multi-LoRA serving.

## References

1. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
2. [Punica: Multi-Tenant LoRA Serving](https://arxiv.org/abs/2310.18547)
3. [S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285)
4. [vLLM LoRA adapters docs](https://docs.vllm.ai/en/latest/features/lora.html)
5. [SGLang](https://github.com/sgl-project/sglang)
