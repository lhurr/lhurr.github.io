---
title: Dynamic Multi-LoRA Serving
description: How well a single GPU serves many LoRA adapters at once, benchmarked across vLLM, SGLang and naive PEFT.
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
A clever alternative is dynamic multi-LoRA serving: keep 1 copy of the base model on the GPU and apply each request's small adapter on the fly, so that 1 batch can contain requests for many different adapters.

In this blog, we compare 4 setups to see how well this works in practice:

1. **vLLM** with its Punica-style LoRA kernels
2. **SGLang**, with both its `triton` and `csgmv` LoRA backends
3. **Naive Hugging Face PEFT**, a server that groups requests by adapter and switches adapters between sub-batches
4. **Merged single adapter**, where the adapter is folded into the base weights

Most experiments runs with LLaMA 3.1 8B, Qwen3-8B, Qwen3-14B and Qwen3-32B-FP8.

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

All timing runs used a single idle H100 GPU (80 GB), with plenty of host RAM.
vLLM and SGLang ran with the same settings: bf16, 4,096 max context, same tokenizer, and prefix/radix caching off.

We trained 13 bf16 adapters over 6 domains (Medical, Legal, Finance, Text-to-SQL, Math, Customer Support) across `r = 8, 16, 64` and both target-module settings.

For the scale tests (up to 1,000 adapters) we generated 1k+ synthetic adapters with random weights of the same shapes.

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

*`c` = concurrency, the number of requests in flight at once.*

Enabling LoRA support costs vLLM 0.2% when requests hit the base model. On the other hand, SGLang suffers 10.6%, because its LoRA wrappers change the execution graph even for batches with no adapter.

### By rank and target modules (c=64)

| System | Target modules | r=8 | r=16 | r=64 |
|---|---|---:|---:|---:|
| vLLM | `attn-only` | 3,517 (-19.4%) | 3,588 (-17.8%) | 3,259 (-25.3%) |
| vLLM | `all-linear` | 3,523 (-19.3%) | 3,589 (-17.8%) | 3,248 (-25.6%) |
| SGLang `csgmv` | `attn-only` | 3,767 (-8.6%) | 3,733 (-9.5%) | 3,468 (-15.9%) |
| SGLang `csgmv` | `all-linear` | 3,202 (-22.3%) | 3,178 (-22.9%) | 2,682 (-34.9%) |
| SGLang `triton` | `attn-only` | 3,591 (-12.9%) | 3,571 (-13.4%) | 2,816 (-31.7%) |
| SGLang `triton` | `all-linear` | 2,910 (-29.4%) | 2,885 (-30.0%) | 1,647 (-60.0%) |

*Throughput in tok/s at `c=64` (64 requests in flight at once), with the drop vs each engine's own base model.*

There are 2 takeaways here:

1. **A single adapter costs about 10-30% of throughput.**
   If a server only ever serves 1 adapter, merge it into the model and the cost goes away.
2. **On vLLM, adapting fewer layers doesn't make it faster.**
   vLLM runs the adapter path on all 7 layers either way, while SGLang gets 17-29% faster with `attn-only` adapters.

## Mixing many adapters in a batch

To isolate the batching cost from swapping cost, we pre-allocated 64 GPU slots so every adapter stayed on the GPU, held concurrency at 64, and spread requests uniformly over `k = 1` to `64` distinct `r=16 all-linear` adapters.

![[images/multi-lora-hetero-batching.png]]
*Speed as more different adapters share the same batch. Every adapter is already on the GPU, so no loading time is included.*

**Naive PEFT** falls off roughly as $1/k$.
Each adapter group gets its own forward pass, so with `k` groups the GPU streams all 16 GB of base weights `k` times per decode step while each sub-batch shrinks to `64 / k` requests.
Decode is already [[Prefill and Decode#Decode|memory-bandwidth-bound]], so reading the weights `k` times costs close to `k` times as much.
At `k=64` it is 90.6× slower than SGLang `csgmv`.

**SGLang** barely moves.
`csgmv` keeps the same chunked segmented layout no matter how many adapters are in the batch and stays within 1.8% of its single-adapter speed.

**vLLM** declines steadily, losing 34% by `k=64`, where SGLang `csgmv` is 68.7% faster.
(vLLM starts lower here than in the single-adapter section, `2,798` vs `3,589 tok/s`, because this run reserves 64 slots, and vLLM gets slower as the slot count grows.)

Profiling vLLM at 16 adapters shows its LoRA kernels already take 42.1% of GPU time, almost as much as all base matmuls combined (47.5%).
The expand kernel ($(xA)B$) takes 2.5× longer than the shrink kernel ($xA$) because it reads the wider `B` matrices and accumulates into the full hidden and MLP activations.
By `k=64` the active adapters add up to `5.4 GB`, far more than fits in the GPU's on-chip cache, and each adapter averages 1 token per decode step, so each kernel block does very little useful work per byte it loads.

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

We timed each hop over 20 trials.

![[images/multi-lora-cold-start.png]]
*Time per tier for an 84 MB `r=16 all-linear` adapter. Log scale, so each gridline is 10×.*

Copying from regular (pageable) RAM is about 4× slower than from pinned RAM, because CUDA has to copy it through a pinned buffer first.
A cold disk read is about 80× slower than the pinned copy, and the OS page cache only helps if the file was read recently.
Hub downloads also vary a lot, from 390 ms to over 1 s across trials.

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

| Pattern | vLLM goodput | vLLM p99 TTFT | SGLang `csgmv` goodput | SGLang p99 TTFT |
|---|---:|---:|---:|---:|
| `Zipf(1.5)` | 9.45 | 13.57 s | 9.80 | 6.82 s |
| `Zipf(1.0)` | 4.06 | 20.07 s | 4.13 | 15.80 s |
| `Uniform` | 1.31 | 21.29 s | 1.38 | 18.85 s |
| `Round-robin` | 0.74 | 25.92 s | 0.76 | 25.32 s |

*All at 16 req/s offered load. Goodput in req/s.*

Under uniform traffic at 16 req/s, p99 TPOT is only `16-18 ms`, a third of the 50 ms budget, so the GPU has plenty of compute left.
Even so, the slowest requests wait around 20 s for their first token.

The cause is slot turnover.
Each 128-token request takes about `1.6 s` to finish, so an 8-slot pool can bring in at most about 5 new adapters per second.
A request for a 9th adapter sits in the admission queue until 1 of the 8 active adapters has no requests left and its slot frees up.
Under `Zipf(1.5)`, the top 8 adapters get roughly 80% of the traffic, so most requests land on an adapter that is already loaded, and goodput is 7.1× higher than uniform.

SGLang `csgmv` beats vLLM at every load point.
Its decode is about 20% faster, so slots drain sooner, which halves `Zipf(1.5)` p99 TTFT at 16 req/s.

### Pool size

| Adapters in the pool | 8 req/s (goodput / p99 TTFT) | 16 req/s (goodput / p99 TTFT) |
|---|---:|---:|
| `N=10` | 7.42 / 0.28 s | 13.23 / 3.28 s |
| `N=100` | 2.71 / 6.26 s | 4.06 / 20.07 s |
| `N=1000` | 1.12 / 10.54 s | 1.25 / 34.41 s |

*vLLM, `Zipf(1.0)`, 8 GPU slots, with the CPU cache large enough to hold every adapter.*

Shrinking the pool from 100 to 10 adapters more than triples goodput at 16 req/s.
A bigger CPU cache helps less (about +11% throughput, see the ablations below), because once adapters are in RAM the 8 GPU slots are still the bottleneck.

The 2 engines also manage host RAM differently.
vLLM has a 3-tier cache that evicts unused adapters from RAM back to disk when `N` exceeds the CPU cache size.
SGLang needs host-RAM capacity of at least `N` and keeps every registered adapter in RAM until you explicitly unload it.

## Ablations

Each row changes 1 vLLM setting on the `N = 100`, `Zipf(1.0)`, `16 req/s` workload.

| Setting changed | Throughput | Change | p99 TTFT | Change | Why |
|---|---:|---:|---:|---:|---|
| CUDA graphs on (vs eager) | 681 → 1,372 | +101.6% | 58.7 → 17.8 s | -69.7% | Removes CPU kernel-launch overhead on every decode step |
| CPU cache 100 (vs 8) | 1,247 → 1,380 | +10.7% | 21.3 → 17.5 s | -17.7% | Tail adapters no longer reload from disk |
| Prefix caching on | 1,372 → 1,438 | +4.8% | 17.8 → 15.0 s | -15.4% | Reuses KV for repeated prompts on the same adapter |

*Throughput in tok/s.*

CUDA graphs are the biggest single win: turning them off halves throughput and more than triples p99 TTFT.

Both engines key their prefix/radix caches on `(adapter_id, prompt_tokens)`, so the same prompt routed to 2 different adapters never shares KV.
That is the correct behaviour, since the adapter changes the keys and values, but it means [[Inference Optimizations#Prefix caching|prefix caching]] helps less as traffic spreads across more adapters.

### Pinning hot adapters

Pinning locks selected adapters into GPU slots so they are never evicted.
We pinned the 4 most popular adapters out of 8 slots.

![[images/multi-lora-pinning.png]]
*p99 TTFT for the 4 hottest adapters and the remaining 96, with and without pinning (SGLang `csgmv`, N=100, 8 slots, Zipf(1.0), 16 req/s).*

The hot adapters never wait for a slot.
The other 96 adapters now compete for 4 dynamic slots instead of 8, so their median wait rises from 7.1 s to 11.6 s and total throughput drops 18.9%.
Pinning makes sense for a few tenants with strict SLAs, as long as the other tenants can absorb a slower tail.

## Quality and routing

All the systems numbers assume each request reaches the right adapter.
To see what that is worth, we evaluated the base model and all 6 real adapters live through vLLM on 200 held-out examples per domain, routing every domain's prompts through every adapter.

![[images/multi-lora-routing-matrix.png]]
*Each cell shows the score when that domain's prompts (column) go to that adapter (row). Colour is the change vs the base model.*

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

*`c` = concurrency, the number of requests in flight at once.*

Qwen3-8B behaves almost exactly like Llama-3.1-8B, so the 8B results aren't specific to a single model family.
Single-adapter overhead stays in the 15-20% range from 8B to 32B, since the base FLOPs and the LoRA projection sizes grow together.

The multi-tenant numbers get much worse with size.
At 32B-FP8, goodput is 2.2× lower and p99 TTFT is 7× higher (`44.1 s` vs `6.3 s`) than at 8B.
Slower decode means each request holds its adapter slot longer, so the same 8-slot pool turns over more slowly, which is the same slot bottleneck from the multi-tenant section.

## Production recommendations

1. **Pick the engine by how many adapters you mix.**
   Use SGLang `csgmv` when batches often mix many adapters or ranks.
   Use vLLM when most requests skip adapters or each server handles only a few.
2. **Send each adapter's traffic to the same servers.**
   Each server then juggles fewer adapters, so requests wait less for a GPU slot: 10 adapters per server kept about 13 req/s on time, 100 kept about 4.
3. **Keep adapters in RAM, not on disk.**
   100 adapters fit in about 8 GB of RAM, and loading one from RAM takes about 15 ms instead of 300+ ms from disk.

## References

1. [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685)
2. [Punica: Multi-Tenant LoRA Serving](https://arxiv.org/abs/2310.18547)
3. [S-LoRA: Serving Thousands of Concurrent LoRA Adapters](https://arxiv.org/abs/2311.03285)
4. [vLLM LoRA adapters docs](https://docs.vllm.ai/en/latest/features/lora.html)
5. [SGLang](https://github.com/sgl-project/sglang)
