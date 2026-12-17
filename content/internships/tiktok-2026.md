---
title: "TikTok (Spring 2026)"
tags: [internship, tiktok, ml-engineering, search, nlp]
---

**Team:** Search

**Period:** Spring 2026

## What I Worked On

I interned at TikTok Search team during 2026 spring. I primarily worked on serving and scaling location signals to the search engine for downstream retrieval and ranking. I worked with C++ and Python.

### Background

I worked on a **query understanding module** for **"where" based queries** in TikTok search, handling 3 types of queries.

A "where" based query is one that is seeking a **local life service**: where to eat, where to stay, where to go next. What the user is after is a **==Point of Interest (POI)==**, a single physical place in the map database, such as an F&B outlet, a hotel, a mall or an airport, each with its own name, coordinates, category and metadata.


<figure class="dg">
<svg viewBox="0 0 720 222" role="img" aria-label="Three query types. Exact search, for example mcdonald's orchard, has one right POI. Fuzzy search, for example good coffee near me, has many valid POIs. Landmark search, for example hotels near lax, anchors on a landmark and searches nearby.">
  <defs>
    <marker id="bg-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <path class="rule" d="M240,14 L240,208"/>
  <path class="rule" d="M480,14 L480,208"/>
  <text class="t-cap" x="14" y="26">01 · EXACT</text>
  <rect class="chip" x="24" y="40" width="192" height="26" rx="6"/>
  <text class="t-m" x="120" y="57" text-anchor="middle">mcdonald's orchard</text>
  <path class="line" d="M120,72 L120,94" marker-end="url(#bg-a)"/>
  <rect class="box-key" x="48" y="102" width="144" height="20" rx="5"/>
  <text class="t-s" x="120" y="116" text-anchor="middle">the one outlet</text>
  <rect class="chip" x="48" y="126" width="144" height="20" rx="5"/>
  <rect class="chip" x="48" y="150" width="144" height="20" rx="5"/>
  <text class="t-s" x="120" y="196" text-anchor="middle">one right POI</text>
  <text class="t-cap" x="254" y="26">02 · FUZZY</text>
  <rect class="chip" x="264" y="40" width="192" height="26" rx="6"/>
  <text class="t-m" x="360" y="57" text-anchor="middle">good coffee near SF</text>
  <path class="line" d="M360,72 L360,94" marker-end="url(#bg-a)"/>
  <rect class="box-mem" x="288" y="102" width="144" height="20" rx="5"/>
  <rect class="box-mem" x="288" y="126" width="144" height="20" rx="5"/>
  <rect class="box-mem" x="288" y="150" width="144" height="20" rx="5"/>
  <text class="t-s" x="360" y="196" text-anchor="middle">many valid POIs</text>
  <text class="t-cap" x="494" y="26">03 · LANDMARK</text>
  <rect class="chip" x="504" y="40" width="192" height="26" rx="6"/>
  <text class="t-m" x="600" y="57" text-anchor="middle">hotels near lax</text>
  <path class="line" d="M600,72 L600,94" marker-end="url(#bg-a)"/>
  <rect class="box-ghost" x="518" y="100" width="164" height="72" rx="36"/>
  <rect class="box-key" x="564" y="124" width="72" height="24" rx="6"/>
  <text class="t-m" x="600" y="140" text-anchor="middle">lax</text>
  <text class="t-s" x="600" y="196" text-anchor="middle">anchor, then search nearby</text>
</svg>
</figure>

### Optimising Small Language Models (SLM) for local search

I designed and optimized **Small Language Models** for **query rewriting** and **Point of Interest (POI) listwise selection**. Given a query with a local life service intent, the pipeline works as follows:

<figure class="dg">
<svg viewBox="0 0 720 384" role="img" aria-label="The raw query hotels near lax feeds three signals into the low latency recall module, which runs location-based and vertical recall: the original query, the SLM rewrite los angeles international airport, and the entity span lax tagged by NER. Recall returns candidate POIs with metadata, and listwise selection, done by the SLM, picks Los Angeles International Airport.">
  <defs>
    <marker id="t1-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="t1-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-key" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="t1-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-mem" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <rect class="box" x="10" y="96" width="160" height="68" rx="10"/>
  <text class="t-h" x="24" y="120">Raw query</text>
  <rect class="chip" x="34" y="130" width="112" height="24" rx="6"/>
  <text class="t-m" x="90" y="146" text-anchor="middle">hotels near lax</text>
  <path class="line" d="M170,130 C202,130 192,52 214,52 L226,52" marker-end="url(#t1-a)"/>
  <path class="line" d="M170,130 L226,130" marker-end="url(#t1-a)"/>
  <path class="line" d="M170,130 C202,130 192,208 214,208 L226,208" marker-end="url(#t1-a)"/>
  <rect class="box-key" x="230" y="20" width="220" height="64" rx="10"/>
  <text class="t-h" x="246" y="44">Query rewriting</text>
  <rect class="chip" x="406" y="31" width="38" height="18" rx="9"/>
  <text class="t-m" x="425" y="44" text-anchor="middle">SLM</text>
  <rect class="chip" x="246" y="54" width="196" height="22" rx="5"/>
  <text class="t-s" x="344" y="69" text-anchor="middle">los angeles international airport</text>
  <rect class="box-mem" x="230" y="98" width="220" height="64" rx="10"/>
  <text class="t-h" x="246" y="122">NER</text>
  <text class="t-s" x="282" y="122">tags the entity span</text>
  <rect class="chip" x="246" y="130" width="112" height="24" rx="6"/>
  <rect class="box-mem" x="327.8" y="133" width="23" height="18" rx="3"/>
  <text class="t-m" x="254.2" y="146">hotels near lax</text>
  <text class="t-s" x="368" y="146">entity: lax</text>
  <rect class="box" x="230" y="176" width="220" height="64" rx="10"/>
  <text class="t-h" x="246" y="213">Original query</text>
  <path class="line-key" d="M450,52 L496,52" marker-end="url(#t1-k)"/>
  <path class="line-alt" d="M450,130 L496,130" marker-end="url(#t1-m)"/>
  <path class="line" d="M450,208 L496,208" marker-end="url(#t1-a)"/>
  <rect class="box" x="500" y="20" width="210" height="220" rx="10"/>
  <text class="t-h" x="516" y="48">Low latency</text>
  <text class="t-h" x="516" y="66">recall module</text>
  <circle class="chip" cx="684" cy="52" r="14"/>
  <path class="icon" transform="translate(684 52)" d="M2,-8 L-5,1 L0,1 L-2,8 L5,-1 L0,-1 Z"/>
  <path class="rule" d="M516,86 L694,86"/>
  <circle class="chip" cx="530" cy="114" r="14"/>
  <g class="icon" transform="translate(530 114)"><path d="M0,-7 C-4,-7 -6,-4 -6,-1 C-6,3 0,8 0,8 C0,8 6,3 6,-1 C6,-4 4,-7 0,-7 Z"/><circle cx="0" cy="-1.5" r="2"/></g>
  <text x="552" y="119">Location-based</text>
  <circle class="chip" cx="530" cy="152" r="14"/>
  <g class="icon" transform="translate(530 152)"><path d="M0,-7 L8,-3 L0,1 L-8,-3 Z"/><path d="M-8,1 L0,5 L8,1"/><path d="M-8,5 L0,9 L8,5"/></g>
  <text x="552" y="157">Vertical</text>
  <path class="rule" d="M516,182 L694,182"/>
  <text class="t-s" x="516" y="204">searches with all three</text>
  <text class="t-s" x="516" y="220">signals at once</text>
  <path class="line" d="M605,242 L605,254 C605,260 601,264 595,264 L130,264 C124,264 120,268 120,274 L120,283" marker-end="url(#t1-a)"/>
  <text class="t-s" x="360" y="257" text-anchor="middle">candidate POIs + metadata</text>
  <rect class="zone" x="10" y="286" width="220" height="90" rx="10"/>
  <rect class="chip" x="20" y="296" width="200" height="20" rx="5"/>
  <text class="t-s" x="120" y="310" text-anchor="middle">Los Angeles International Airport</text>
  <rect class="chip" x="20" y="321" width="200" height="20" rx="5"/>
  <text class="t-s" x="120" y="335" text-anchor="middle">Hilton LA Airport · hotel</text>
  <rect class="chip" x="20" y="346" width="200" height="20" rx="5"/>
  <text class="t-s" x="120" y="360" text-anchor="middle">LAX-it · rideshare pickup</text>
  <path class="line" d="M234,331 L266,331" marker-end="url(#t1-a)"/>
  <rect class="box-key" x="270" y="297" width="200" height="68" rx="10"/>
  <text class="t-h" x="286" y="323">Listwise selection</text>
  <rect class="chip" x="420" y="310" width="38" height="18" rx="9"/>
  <text class="t-m" x="439" y="323" text-anchor="middle">SLM</text>
  <text class="t-s" x="286" y="347">scores all candidates together</text>
  <path class="line-key" d="M474,331 L506,331" marker-end="url(#t1-k)"/>
  <rect class="box-key" x="510" y="315" width="200" height="32" rx="8"/>
  <text class="t-s" x="610" y="335" text-anchor="middle">Los Angeles International Airport</text>
  <text class="t-cap" x="610" y="305" text-anchor="middle">BEST POI</text>
</svg>
</figure>

1. **Query rewriting**: the SLM rewrites the raw query to a POI name (e.g. *hotels near lax* → *los angeles international airport*)
2. **NER**: a named entity recognition module tags the entity span in the raw query as written (e.g. *lax*)
3. **Low latency recall module**: retrieve candidate POIs and their metadata using location-based and vertical recall, with three sources as input: the original query, the rewritten query and the NER entity
4. **Listwise selection**: select the single POI that best matches the original query (e.g. *Los Angeles International Airport*)


#### Fine-tuning

To enable resource-efficient serving, I first gathered millions of search logs and labelled them using a data pipeline based on a larger LLM. Since annotation was I/O-bound, I parallelized it with **multithreading** to keep many requests in flight at once. 

As we needed a resource-efficient and lightweight model (in terms of latency and size), I decided to apply **model distillation** with Supervised Fine Tuning (SFT) along with **GRPO** post-training to optimize the small language model.

For GRPO, I designed the reward function to grade the quality of each JSON response and its adherence to the required schema and output format, reinforcing outputs that were both accurate and reliably serializable.

<figure class="dg">
<svg viewBox="0 0 720 252" role="img" aria-label="Training loop. A teacher LLM labels millions of search logs. The SLM is distilled with SFT, then post-trained with GRPO, both on 8 GPUs with ZeRO and bf16. Checkpoints are evaluated with vLLM and an LLM judge with RAG, and the loop repeats.">
  <defs>
    <marker id="t2-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="t2-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-key" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="t2-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-mem" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <rect class="box" x="9" y="40" width="150" height="90" rx="10"/>
  <text class="t-h" x="25" y="66">Label</text>
  <text class="t-s" x="25" y="88">millions of search logs,</text>
  <text class="t-s" x="25" y="104">labelled by a teacher LLM</text>
  <text class="t-s" x="25" y="120">with multithreaded calls</text>
  <path class="line" d="M163,85 L189,85" marker-end="url(#t2-a)"/>
  <rect class="box-key" x="193" y="40" width="150" height="90" rx="10"/>
  <text class="t-h" x="209" y="66">Distil (SFT)</text>
  <text class="t-s" x="209" y="88">the student SLM learns</text>
  <text class="t-s" x="209" y="104">to copy the teacher's</text>
  <text class="t-s" x="209" y="120">labels</text>
  <path class="line-key" d="M347,85 L373,85" marker-end="url(#t2-k)"/>
  <rect class="box-key" x="377" y="40" width="150" height="90" rx="10"/>
  <text class="t-h" x="393" y="66">GRPO</text>
  <text class="t-s" x="393" y="88">reward grades answer</text>
  <text class="t-s" x="393" y="104">quality, JSON schema</text>
  <text class="t-s" x="393" y="120">and output format</text>
  <path class="line" d="M531,85 L557,85" marker-end="url(#t2-a)"/>
  <rect class="box" x="561" y="40" width="150" height="90" rx="10"/>
  <text class="t-h" x="577" y="66">Evaluate</text>
  <text class="t-s" x="577" y="88">vLLM batch scoring,</text>
  <text class="t-s" x="577" y="104">graded by an LLM judge</text>
  <text class="t-s" x="577" y="120">with RAG context</text>
  <rect class="zone" x="193" y="146" width="334" height="26" rx="6"/>
  <text class="t-cap" x="360" y="163" text-anchor="middle">8 GPUs · ZeRO · BF16</text>
  <path class="line-mem" d="M596,132 L596,200 C596,210 590,214 580,214 L100,214 C90,214 84,210 84,200 L84,136" marker-end="url(#t2-m)"/>
  <text class="t-s" x="340" y="236" text-anchor="middle">iterate: new data augmentations, Multi LoRA/QLoRA, next checkpoint</text>
</svg>
</figure>

The models were trained using an **8x GPU cluster** using **ZeRO optimization**. This meant instead of duplicating the optimizer states, gradients and parameters on every GPU, ZeRO (Zero Redundancy Optimizer) partitions them across the 8 GPUs:

<figure class="dg">
<svg viewBox="0 0 720 246" role="img" aria-label="Per-GPU memory for the model states on 8 GPUs. Without ZeRO each GPU holds 16 GB. Stage 1 shards optimizer states, 5.5 GB. Stage 2 also shards gradients, 3.75 GB. Stage 3 also shards parameters, 2 GB.">
  <rect class="bar-a" x="150" y="13" width="12" height="12" rx="2"/>
  <text class="t-s" x="168" y="23">parameters (bf16, 2 GB)</text>
  <rect class="bar-b" x="312" y="13" width="12" height="12" rx="2"/>
  <text class="t-s" x="330" y="23">gradients (bf16, 2 GB)</text>
  <rect class="bar-c" x="468" y="13" width="12" height="12" rx="2"/>
  <text class="t-s" x="486" y="23">optimizer states (fp32, 12 GB)</text>
  <text class="t-h" x="10" y="68">No ZeRO</text>
  <text class="t-s" x="10" y="84">all replicated</text>
  <rect class="bar-a" x="150" y="57" width="60" height="26"/>
  <rect class="bar-b" x="210" y="57" width="60" height="26"/>
  <rect class="bar-c" x="270" y="57" width="360" height="26"/>
  <text class="t-h" x="642" y="75">16 GB</text>
  <text class="t-h" x="10" y="118">Stage 1</text>
  <text class="t-s" x="10" y="134">shard optimizer</text>
  <rect class="bar-a" x="150" y="107" width="60" height="26"/>
  <rect class="bar-b" x="210" y="107" width="60" height="26"/>
  <rect class="bar-c" x="270" y="107" width="45" height="26"/>
  <rect class="box-ghost" x="315" y="107" width="315" height="26" rx="2"/>
  <text class="t-s" x="472" y="124" text-anchor="middle">freed: room for bigger batches and longer sequences</text>
  <text class="t-h" x="642" y="125">5.5 GB</text>
  <text class="t-h" x="10" y="168">Stage 2</text>
  <text class="t-s" x="10" y="184">+ gradients</text>
  <rect class="bar-a" x="150" y="157" width="60" height="26"/>
  <rect class="bar-b" x="210" y="157" width="7.5" height="26"/>
  <rect class="bar-c" x="217.5" y="157" width="45" height="26"/>
  <rect class="box-ghost" x="262.5" y="157" width="367.5" height="26" rx="2"/>
  <text class="t-h" x="642" y="175">3.75 GB</text>
  <text class="t-h" x="10" y="218">Stage 3</text>
  <text class="t-s" x="10" y="234">+ parameters</text>
  <rect class="bar-a" x="150" y="207" width="7.5" height="26"/>
  <rect class="bar-b" x="157.5" y="207" width="7.5" height="26"/>
  <rect class="bar-c" x="165" y="207" width="45" height="26"/>
  <rect class="box-ghost" x="210" y="207" width="420" height="26" rx="2"/>
  <text class="t-h" x="642" y="225">2 GB</text>
</svg>
</figure>

This helped free up GPU memory for larger per device batch sizes and longer sequences, which shortened each distillation and GRPO iteration. To further squeeze performance and memory, I applied **bf16 mixed precision**, which roughly halves activation memory and runs matmuls on the GPU's tensor cores, while keeping fp32's dynamic range so no loss scaling was needed.


#### Optimisation techniques

<figure class="dg">
<svg viewBox="0 0 720 278" role="img" aria-label="Three techniques. One, augmentation: the candidate list is shuffled so the labelled POI moves to a new position, which removes position bias. Two, output format: instead of printing the full POI name, the model prints its index in the list, so the decode is one token. Three, one model: fuzzy, landmark and exact search plus rewrite and selection are handled by a single SLM, replacing four models.">
  <defs>
    <marker id="t9-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="t9-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-key" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <path class="rule" d="M242,16 L242,258"/>
  <path class="rule" d="M482,16 L482,258"/>
  <text class="t-cap" x="14" y="26">01 · AUGMENTATION</text>
  <text class="t-h" x="14" y="50">Shuffle the candidates</text>
  <rect class="chip" x="40" y="68" width="160" height="20" rx="5"/>
  <text class="t-m" x="52" y="82">A</text>
  <rect class="box-key" x="40" y="92" width="160" height="20" rx="5"/>
  <text class="t-m" x="52" y="106">B</text>
  <rect class="chip" x="40" y="116" width="160" height="20" rx="5"/>
  <text class="t-m" x="52" y="130">C</text>
  <path class="line" d="M120,142 L120,164" marker-end="url(#t9-a)"/>
  <rect class="chip" x="40" y="170" width="160" height="20" rx="5"/>
  <text class="t-m" x="52" y="184">C</text>
  <rect class="chip" x="40" y="194" width="160" height="20" rx="5"/>
  <text class="t-m" x="52" y="208">A</text>
  <rect class="box-key" x="40" y="218" width="160" height="20" rx="5"/>
  <text class="t-m" x="52" y="232">B</text>
  <text class="t-s" x="120" y="256" text-anchor="middle">no position bias</text>
  <text class="t-cap" x="254" y="26">02 · OUTPUT</text>
  <text class="t-h" x="254" y="50">Predict the index</text>
  <rect class="tag" x="266" y="92" width="196" height="24" rx="6"/>
  <text class="t-m" x="364" y="107" text-anchor="middle">Los Angeles Intl Airport</text>
  <path class="strike" d="M276,104 L452,104"/>
  <path class="line" d="M364,124 L364,148" marker-end="url(#t9-a)"/>
  <rect class="box-key" x="324" y="154" width="80" height="48" rx="10"/>
  <text class="t-h" x="364" y="186" text-anchor="middle" style="font-size:26px">2</text>
  <text class="t-s" x="364" y="256" text-anchor="middle">1 token, always a real candidate</text>
  <text class="t-cap" x="494" y="26">03 · ONE MODEL</text>
  <text class="t-h" x="494" y="50">Unify the tasks</text>
  <rect class="chip" x="494" y="68" width="66" height="20" rx="5"/>
  <text class="t-m" x="527" y="82" text-anchor="middle">fuzzy</text>
  <rect class="chip" x="566" y="68" width="78" height="20" rx="5"/>
  <text class="t-m" x="605" y="82" text-anchor="middle">landmark</text>
  <rect class="chip" x="650" y="68" width="56" height="20" rx="5"/>
  <text class="t-m" x="678" y="82" text-anchor="middle">exact</text>
  <rect class="chip" x="520" y="96" width="78" height="20" rx="5"/>
  <text class="t-m" x="559" y="110" text-anchor="middle">rewrite</text>
  <rect class="chip" x="606" y="96" width="78" height="20" rx="5"/>
  <text class="t-m" x="645" y="110" text-anchor="middle">selection</text>
  <path class="line-key" d="M600,124 L600,150" marker-end="url(#t9-k)"/>
  <rect class="box-key" x="534" y="156" width="132" height="46" rx="10"/>
  <text class="t-h" x="600" y="184" text-anchor="middle">1 unified SLM</text>
  <text class="t-s" x="600" y="256" text-anchor="middle">4 models → 1</text>
</svg>
</figure>


#### Evaluation

As we did not have a set of 'golden' labels, I designed and implemented an **LLM as a judge** approach to evaluate the models.
The judge scores each prediction against a **rubric**, and I grounded it with **Google** results so the factual checks (does this POI actually exist, is it the one the query is asking for) run against real place data rather than whatever the judge happens to know.
A query can also point to several POI entries for the same physical place, so when the judge says no match I fall back to the **haversine distance** between the predicted POI and the expected one, and count it as a match when they sit within the threshold.

```mermaid
flowchart LR
    P["Model prediction"] --> J["LLM as a judge"]
    R["Rubric"] --> J
    G["Google place data"] --> J
    J -->|match| M["Match"]
    J -->|no match| H["Haversine distance measurement"]
    H -->|within threshold| M
    H -->|too far| X["No match"]
```

Eventually, after many rounds of optimization and performance measurements, the final model achieved an overall average **==~94% precision/recall==** across landmark/exact/fuzzy searches.


### Trade-offs and what didn't work

<figure class="dg">
<svg viewBox="0 0 720 300" role="img" aria-label="Two things that did not work. One, parameter efficient fine tuning: LoRA and QLoRA checkpoints came out 4 to 5 percent worse than full fine tuning, so the final model stayed on full fine tuning. Two, model size: going from 1B to 13B parameters only bought about 2.5 percent of quality, for 13 times the GPU memory to serve, about 2 GB against 26 GB of bf16 weights.">
  <defs>
    <marker id="ta-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <path class="rule" d="M360,16 L360,284"/>
  <text class="t-cap" x="14" y="26">01 · FINE TUNING</text>
  <text class="t-h" x="14" y="50">LoRA and QLoRA</text>
  <rect class="tag" x="56" y="84" width="248" height="46" rx="10"/>
  <circle class="chip" cx="86" cy="107" r="17"/>
  <g class="icon-bad" transform="translate(86 107)"><rect x="-9" y="-8" width="6" height="16" rx="1"/><rect x="1" y="-3" width="9" height="6" rx="1"/></g>
  <text class="t-h" x="116" y="113">LoRA</text>
  <rect class="tag" x="56" y="140" width="248" height="46" rx="10"/>
  <circle class="chip" cx="86" cy="163" r="17"/>
  <g class="icon-bad" transform="translate(86 163)"><path d="M0,-9 L0,2"/><path d="M-5,-3 L0,2 L5,-3"/><path d="M-8,7 L8,7"/></g>
  <text class="t-h" x="116" y="169">QLoRA</text>
  <text class="t-s" x="180" y="212" text-anchor="middle">quality vs full fine tuning</text>
  <text class="t-num-bad" x="180" y="240" text-anchor="middle"><tspan style="font-size:13px">▼</tspan> 4-5%</text>
  <text class="t-cap" x="394" y="26">02 · MODEL SIZE</text>
  <text class="t-h" x="394" y="50">Scaling to 13B</text>
  <rect class="box-key" x="445" y="103" width="50" height="36" rx="8"/>
  <text class="t-h" x="470" y="126" text-anchor="middle">1B</text>
  <text class="t-s" x="470" y="180" text-anchor="middle">2 GB</text>
  <path class="line" d="M499,121 L525,121" marker-end="url(#ta-a)"/>
  <rect class="tag" x="529" y="83" width="120" height="76" rx="10"/>
  <text class="t-h" x="589" y="128" text-anchor="middle">13B</text>
  <text class="t-s" x="589" y="180" text-anchor="middle">26 GB</text>
  <text class="t-s" x="545" y="206" text-anchor="middle">bf16 weights to serve</text>
  <text class="t-num" x="489" y="246" text-anchor="middle"><tspan style="font-size:13px">▲</tspan> ~2.5%</text>
  <text class="t-s" x="489" y="266" text-anchor="middle">quality</text>
  <text class="t-num-bad" x="615" y="246" text-anchor="middle"><tspan style="font-size:13px">▲</tspan> 13×</text>
  <text class="t-s" x="615" y="266" text-anchor="middle">GPU memory</text>
</svg>
</figure>

- **Multi LoRA/QLoRA**: around **4-5% worse** than full fine tuning
- **13B**: only about **2.5%** better than a 1B model, for roughly **13× the GPU memory** to serve (about **2 GB → 26 GB** of bf16 weights), + slower decode

### Nearline Cache Serving

The location signals I worked on are served across 3 layers, offline, nearline and online. The ultimate goal is to have a good coverage when a search happens.

<figure class="dg">
<svg viewBox="0 0 720 270" role="img" aria-label="Three serving tiers feed the search engine. Offline: daily Spark and Hive ETL jobs write precomputed signals to a data cache. Nearline: a query stream goes through Kafka and Flink into a fast cache, with metrics for throughput, cache hit rate and latency. Online: signals computed at query time, such as BERT anchor search.">
  <defs>
    <marker id="t6-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="t6-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-key" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <text class="t-h" x="10" y="42">Offline</text>
  <text class="t-s" x="10" y="58">daily batch</text>
  <rect class="box" x="140" y="25" width="290" height="40" rx="8"/>
  <text x="156" y="42">Spark + Hive ETL jobs</text>
  <text class="t-s" x="156" y="57">precomputed signals, posterior clicks</text>
  <path class="line" d="M430,45 L456,45" marker-end="url(#t6-a)"/>
  <rect class="box" x="460" y="27" width="110" height="36" rx="8"/>
  <text class="t-m" x="515" y="49" text-anchor="middle">data cache</text>
  <path class="line" d="M570,45 L600,45" marker-end="url(#t6-a)"/>
  <rect class="zone" x="0" y="82" width="590" height="114" rx="10"/>
  <text class="t-h" x="10" y="117">Nearline</text>
  <text class="t-s" x="10" y="133">ms, cached</text>
  <text class="t-s" x="10" y="149">and kept recent</text>
  <rect class="box" x="140" y="102" width="86" height="36" rx="8"/>
  <text class="t-m" x="183" y="124" text-anchor="middle">queries</text>
  <path class="line-key" d="M226,120 L250,120" marker-end="url(#t6-k)"/>
  <rect class="box-key" x="254" y="102" width="70" height="36" rx="8"/>
  <text class="t-h" x="289" y="125" text-anchor="middle">Kafka</text>
  <path class="line-key" d="M324,120 L348,120" marker-end="url(#t6-k)"/>
  <rect class="box-key" x="352" y="102" width="70" height="36" rx="8"/>
  <text class="t-h" x="387" y="125" text-anchor="middle">Flink</text>
  <path class="line-key" d="M422,120 L456,120" marker-end="url(#t6-k)"/>
  <rect class="box-mem" x="460" y="102" width="110" height="36" rx="8"/>
  <text class="t-m" x="515" y="124" text-anchor="middle">fast cache</text>
  <path class="line-key" d="M570,120 L600,120" marker-end="url(#t6-k)"/>
  <rect class="box-ghost" x="254" y="150" width="316" height="30" rx="6"/>
  <text class="t-m" x="412" y="169" text-anchor="middle">metrics: throughput · hit rate · latency</text>
  <text class="t-h" x="10" y="230">Online</text>
  <text class="t-s" x="10" y="246">ms, live</text>
  <rect class="box" x="140" y="216" width="430" height="36" rx="8"/>
  <text x="156" y="239">computed at query time, e.g. BERT anchor search</text>
  <path class="line" d="M570,234 L600,234" marker-end="url(#t6-a)"/>
  <rect class="box" x="604" y="25" width="106" height="227" rx="10"/>
  <text class="t-h" x="657" y="134" text-anchor="middle">Search</text>
  <text class="t-h" x="657" y="152" text-anchor="middle">engine</text>
</svg>
</figure>

I deployed a **Kafka & Flink** nearline cache architecture to continuously ingest queries and update its location signals, serving them to the main search engine in low latency. After integrating the core functionality, I added an observability layer to monitor its metrics (throughput, cache hit rate, latency, etc).

As a result of this nearline solution, we observed a **~15%** increase in coverage across location signals. Consequently, this had resulted in an improvement of conversion rate by **1.1%**, while also serving **thousands of queries per second (QPS)**.

### Online Serving with BERT

To serve location signals in real-time, Small Language Models are not feasible as they take too long. To tackle this, I distilled and tuned a **BERT** model for named entity recognition and pointwise re-ranking, to serve multiple regions.

In contrast to the SLM in the nearline layer, it can afford to be **listwise** in POI matching stage as it receives the full candidate list and scores items relative to one another, capturing inter-candidate dependencies. This is more expressive but requires encoding all candidates together, making latency grow with list size.

At query time, anchor search runs **online**, which meant every millisecond mattered. A **pointwise** model scores each candidate independently, which means it can run in parallel across candidates and its latency stays constant regardless of list size. The cost is that it cannot compare candidates against each other directly, but for NER and first-pass ranking this is an acceptable trade-off.

<figure class="dg">
<svg viewBox="0 0 720 344" role="img" aria-label="Listwise: the nearline SLM reads the query and all N candidates in one pass and picks the best POI, so latency grows with N. Pointwise: the online BERT scores each query and candidate pair independently and in parallel, so latency stays flat as N grows.">
  <defs>
    <marker id="t8-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="t8-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-key" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <text class="t-cap" x="10" y="20">LISTWISE · NEARLINE SLM</text>
  <rect class="chip" x="10" y="36" width="80" height="22" rx="5"/>
  <text class="t-m" x="50" y="51" text-anchor="middle">query</text>
  <rect class="chip" x="10" y="64" width="80" height="22" rx="5"/>
  <text class="t-m" x="50" y="79" text-anchor="middle">POI 1</text>
  <rect class="chip" x="10" y="92" width="80" height="22" rx="5"/>
  <text class="t-m" x="50" y="107" text-anchor="middle">POI 2</text>
  <text class="t-s" x="50" y="126" text-anchor="middle">⋮</text>
  <rect class="chip" x="10" y="132" width="80" height="22" rx="5"/>
  <text class="t-m" x="50" y="147" text-anchor="middle">POI N</text>
  <path class="line-key" d="M90,47 L126,47" marker-end="url(#t8-k)"/>
  <path class="line-key" d="M90,75 L126,75" marker-end="url(#t8-k)"/>
  <path class="line-key" d="M90,103 L126,103" marker-end="url(#t8-k)"/>
  <path class="line-key" d="M90,143 L126,143" marker-end="url(#t8-k)"/>
  <rect class="box-key" x="130" y="34" width="100" height="122" rx="10"/>
  <text class="t-h" x="180" y="82" text-anchor="middle">SLM</text>
  <text class="t-s" x="180" y="102" text-anchor="middle">reads every</text>
  <text class="t-s" x="180" y="118" text-anchor="middle">candidate in</text>
  <text class="t-s" x="180" y="134" text-anchor="middle">one pass</text>
  <path class="line" d="M230,95 L262,95" marker-end="url(#t8-a)"/>
  <rect class="box" x="266" y="76" width="80" height="38" rx="8"/>
  <text class="t-s" x="306" y="99" text-anchor="middle">best POI</text>
  <path class="rule" d="M360,10 L360,166"/>
  <text class="t-cap" x="380" y="20">POINTWISE · ONLINE BERT</text>
  <rect class="chip" x="380" y="36" width="90" height="24" rx="5"/>
  <text class="t-m" x="425" y="52" text-anchor="middle">query, POI 1</text>
  <path class="line" d="M470,48 L496,48" marker-end="url(#t8-a)"/>
  <rect class="box-key" x="500" y="36" width="70" height="24" rx="5"/>
  <text class="t-m" x="535" y="52" text-anchor="middle">BERT</text>
  <path class="line" d="M570,48 L596,48" marker-end="url(#t8-a)"/>
  <rect class="chip" x="600" y="36" width="64" height="24" rx="5"/>
  <text class="t-m" x="632" y="52" text-anchor="middle">score 1</text>
  <rect class="chip" x="380" y="70" width="90" height="24" rx="5"/>
  <text class="t-m" x="425" y="86" text-anchor="middle">query, POI 2</text>
  <path class="line" d="M470,82 L496,82" marker-end="url(#t8-a)"/>
  <rect class="box-key" x="500" y="70" width="70" height="24" rx="5"/>
  <text class="t-m" x="535" y="86" text-anchor="middle">BERT</text>
  <path class="line" d="M570,82 L596,82" marker-end="url(#t8-a)"/>
  <rect class="chip" x="600" y="70" width="64" height="24" rx="5"/>
  <text class="t-m" x="632" y="86" text-anchor="middle">score 2</text>
  <text class="t-s" x="425" y="116" text-anchor="middle">⋮</text>
  <text class="t-s" x="535" y="116" text-anchor="middle">⋮</text>
  <text class="t-s" x="632" y="116" text-anchor="middle">⋮</text>
  <rect class="chip" x="380" y="130" width="90" height="24" rx="5"/>
  <text class="t-m" x="425" y="146" text-anchor="middle">query, POI N</text>
  <path class="line" d="M470,142 L496,142" marker-end="url(#t8-a)"/>
  <rect class="box-key" x="500" y="130" width="70" height="24" rx="5"/>
  <text class="t-m" x="535" y="146" text-anchor="middle">BERT</text>
  <path class="line" d="M570,142 L596,142" marker-end="url(#t8-a)"/>
  <rect class="chip" x="600" y="130" width="64" height="24" rx="5"/>
  <text class="t-m" x="632" y="146" text-anchor="middle">score N</text>
  <path class="rule-dash" d="M676,38 L684,38 L684,152 L676,152"/>
  <text class="t-s" x="702" y="95" text-anchor="middle" transform="rotate(90 702 95)">in parallel</text>
  <path class="rule" d="M10,184 L710,184"/>
  <text class="t-cap" x="10" y="210">LATENCY AS THE LIST GROWS</text>
  <path class="rule" d="M80,226 L80,312 L640,312"/>
  <text class="t-s" x="66" y="269" text-anchor="middle" transform="rotate(-90 66 269)">latency</text>
  <text class="t-s" x="360" y="332" text-anchor="middle">candidates in the list (N)</text>
  <path class="line-key" d="M82,288 C260,280 420,258 630,228"/>
  <text class="t-s" x="636" y="232">listwise</text>
  <path class="line-alt" d="M82,288 L630,288"/>
  <text class="t-s" x="636" y="292">pointwise</text>
</svg>
</figure>

**Core business metrics improved:**

<figure class="dg">
<svg viewBox="0 0 720 140" role="img" aria-label="Core business metrics. Point of interest impressions and clicks up about 3 percent. Point of interest click through rate up about 0.9 percent. Point of interest search transaction orders up about 1.1 percent. AI vertical cards coverage up about 5 percent.">
  <path class="rule" d="M180,18 L180,122"/>
  <path class="rule" d="M360,18 L360,122"/>
  <path class="rule" d="M540,18 L540,122"/>
  <text class="t-num" x="90" y="60" text-anchor="middle"><tspan style="font-size:13px">▲</tspan> ~3%</text>
  <text class="t-s" x="90" y="90" text-anchor="middle">POI impressions</text>
  <text class="t-s" x="90" y="108" text-anchor="middle">and clicks</text>
  <text class="t-num" x="270" y="60" text-anchor="middle"><tspan style="font-size:13px">▲</tspan> ~0.9%</text>
  <text class="t-s" x="270" y="90" text-anchor="middle">POI click</text>
  <text class="t-s" x="270" y="108" text-anchor="middle">through rate</text>
  <text class="t-num" x="450" y="60" text-anchor="middle"><tspan style="font-size:13px">▲</tspan> ~1.1%</text>
  <text class="t-s" x="450" y="90" text-anchor="middle">POI search transaction</text>
  <text class="t-s" x="450" y="108" text-anchor="middle">orders</text>
  <text class="t-num" x="630" y="60" text-anchor="middle"><tspan style="font-size:13px">▲</tspan> ~5%</text>
  <text class="t-s" x="630" y="90" text-anchor="middle">AI vertical cards</text>
  <text class="t-s" x="630" y="108" text-anchor="middle">coverage</text>
</svg>
</figure>

<!--
### Data Engineering ETL Expansion

We had an existing ETL pipeline, using **Spark** and **Hive** for data processing alongside separate internal RPC services. It lacked sufficient query intent coverage across many regions. This limited how well downstream retrieval and ranking could serve local queries. To fix this, I enhanced it with **posterior signals** (后验数据) aggregated from user click behaviour in historical search sessions.

I proposed an idea which was to estimate whether a query has **exact** or **fuzzy** intent by looking at how concentrated its clicks are:

- **Exact intent**: clicks are isolated and concentrated on a single POI (e.g. users searching *"McDonald's Orchard"* almost always click the same specific outlet). The query maps very clearly to one specific target.
- **Fuzzy intent**: clicks are spread across many POIs (e.g. *"good coffee near me"* lands on different cafes each time). The query expresses a category or preference rather than a specific destination.

<figure class="dg">
<svg viewBox="0 0 720 240" role="img" aria-label="Illustrative click distributions. For McDonald's Orchard, 86 percent of clicks go to the top POI, so the query has exact intent. For good coffee near me, the top POI gets only 17 percent and clicks spread over many cafes, so the query has fuzzy intent.">
  <text class="t-h" x="20" y="24">“McDonald's Orchard”</text>
  <text class="t-s" x="20" y="42">clicks pile onto one outlet</text>
  <rect class="bar-a" x="30" y="68.2" width="30" height="111.8" rx="2"/>
  <rect class="bar-a" x="68" y="173.5" width="30" height="6.5" rx="1"/>
  <rect class="bar-a" x="106" y="176.1" width="30" height="3.9" rx="1"/>
  <rect class="bar-a" x="144" y="177.4" width="30" height="2.6" rx="1"/>
  <rect class="bar-a" x="182" y="178" width="30" height="2" rx="1"/>
  <rect class="bar-a" x="220" y="178" width="30" height="2" rx="1"/>
  <rect class="bar-a" x="258" y="178" width="30" height="2" rx="1"/>
  <rect class="bar-a" x="296" y="178" width="30" height="2" rx="1"/>
  <text class="t-h" x="45" y="62" text-anchor="middle">86%</text>
  <path class="rule" d="M20,180.5 L336,180.5"/>
  <text class="t-s" x="20" y="197">POIs, ranked by share of clicks</text>
  <rect class="box-key" x="20" y="208" width="214" height="26" rx="6"/>
  <text class="t-s" x="32" y="225">exact intent: weight exact matches</text>
  <path class="rule" d="M360,10 L360,232"/>
  <text class="t-h" x="380" y="24">“good coffee near me”</text>
  <text class="t-s" x="380" y="42">clicks spread across many cafes</text>
  <rect class="bar-b" x="390" y="157.9" width="30" height="22.1" rx="2"/>
  <rect class="bar-b" x="428" y="160.5" width="30" height="19.5" rx="2"/>
  <rect class="bar-b" x="466" y="161.8" width="30" height="18.2" rx="2"/>
  <rect class="bar-b" x="504" y="163.1" width="30" height="16.9" rx="2"/>
  <rect class="bar-b" x="542" y="164.4" width="30" height="15.6" rx="2"/>
  <rect class="bar-b" x="580" y="165.7" width="30" height="14.3" rx="2"/>
  <rect class="bar-b" x="618" y="167" width="30" height="13" rx="2"/>
  <rect class="bar-b" x="656" y="169.6" width="30" height="10.4" rx="2"/>
  <text class="t-h" x="405" y="151" text-anchor="middle">17%</text>
  <path class="rule" d="M380,180.5 L696,180.5"/>
  <text class="t-s" x="380" y="197">POIs, ranked by share of clicks</text>
  <rect class="box-key" x="380" y="208" width="180" height="26" rx="6"/>
  <text class="t-s" x="392" y="225">fuzzy intent: broaden recall</text>
</svg>
<figcaption>Illustrative click shares. How concentrated the clicks are decides whether a query is exact or fuzzy.</figcaption>
</figure>

Converting this into a rule based formula, this classification feeds downstream signals with a more precise prior on what the user actually wants, allowing retrieval and ranking to weight exact-match signals more heavily for exact queries and broaden recall for fuzzy ones. This boosted downstream signal coverage by **10+%**.
-->

## Challenges and What I Learned

1. Picking up C++ very quickly to contribute to production codebases
2. No official ground truth to measure model against
3. Quality & latency trade-offs
4. Ambiguous & fast paced environment

## Reflections

1. Iterate fast with an initial baseline to create a fast feedback loop
2. End to end ownership
3. Navigating ambiguity
