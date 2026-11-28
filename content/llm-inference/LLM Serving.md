---
title: LLM Serving
tags:
  - ml
  - llm
  - inference
  - systems
---

## Overview


## Request Lifecycle

```mermaid
flowchart LR
    A["Client request"] --> B["Router / load balancer"]
    B --> C["Scheduler queue"]
    C --> D["Prefill"]
    D --> E["Decode loop"]
    E --> F["Streamed tokens"]
```



## Scheduling

### Static batching

### Dynamic batching

### Continuous batching

### Chunked prefill

## KV cache

### PagedAttention

### Prefix caching

## Sampling

### Structured outputs

### Speculative decoding

## Model

### Multi GPU serving

## Serving Frameworks

| Framework | Notes |
| --- | --- |
| vLLM | |
| SGLang | |
| TensorRT-LLM | |
| TGI | |

