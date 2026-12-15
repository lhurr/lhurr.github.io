---
title: "PayPal (Summer 2026)"
tags: [internship, paypal, ml-engineering]
---

**Team:** PayPal disputes ML

**Period:** Summer 2026

## What I Worked On

I spent the summer working on agentic search and context retrieval in the disputes domain.

### Background

A **dispute** is opened when a buyer and a seller disagree about a transaction, and someone has to decide who is right. That decision is called an **adjudication**, and by default it is a human agent reading the case. The 2 main dispute types I dealt with were **Item Not Received (INR)** and **Significantly Not As Described (SNAD)**.

<figure class="dg">
<svg viewBox="0 0 720 150" role="img" aria-label="Two dispute types. Item not received, INR, is when the buyer says the parcel never arrived. Significantly not as described, SNAD, is when the item arrived but is not what was ordered.">
  <path class="rule" d="M360,14 L360,136"/>
  <circle class="chip" cx="52" cy="66" r="22"/>
  <g class="icon" transform="translate(52 66)"><rect x="-9" y="-7" width="18" height="14" rx="2" style="stroke-dasharray:3 3"/><path d="M-9,-2 L9,-2" style="stroke-dasharray:3 3"/></g>
  <text class="t-cap" x="92" y="52">01 · INR</text>
  <text class="t-h" x="92" y="76">Item not received</text>
  <text class="t-s" x="92" y="100">the buyer says the parcel</text>
  <text class="t-s" x="92" y="116">never arrived</text>
  <circle class="chip" cx="412" cy="66" r="22"/>
  <g class="icon" transform="translate(412 66)"><rect x="-10" y="-8" width="10" height="10" rx="1"/><circle cx="4" cy="4" r="5"/></g>
  <text class="t-cap" x="452" y="52">02 · SNAD</text>
  <text class="t-h" x="452" y="76">Significantly not as described</text>
  <text class="t-s" x="452" y="100">the item arrived, but it is not</text>
  <text class="t-s" x="452" y="116">what was ordered</text>
</svg>
</figure>

Every dispute a human has to read costs time and money, so the goal is **instant resolution**: when a new case looks like cases that have already been decided, recommend the same resolution straight away instead of queuing it for an agent.

### Instant resolution context retrieval

**Concept:** when a new dispute comes in, we want to recommend a resolution right away, based on how similar cases were decided in the past. I built a context retrieval system that searches across historical resolved cases to find the closest matches, and the adjudication decision is then derived from aggregating the case's nearest neighbours.

<figure class="dg">
<svg viewBox="0 0 720 352" role="img" aria-label="The instant resolution pipeline. A new dispute case, either INR or SNAD, is turned into 200 plus engineered features and a buyer note cleaned by a small language model. Both become embeddings, a structured vector and a text vector. Those query a k-nearest-neighbour search over millions of resolved cases, which returns the top k neighbours with their similarity decayed by age. A local ensemble of LightGBM and XGBoost is trained on those neighbours at query time to produce the adjudication decision.">
  <defs>
    <marker id="p1-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="p1-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-key" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <text class="t-cap" x="10" y="14">REPRESENT</text>
  <rect class="box" x="10" y="56" width="150" height="72" rx="10"/>
  <text class="t-h" x="26" y="82">New dispute</text>
  <rect class="chip" x="26" y="92" width="44" height="22" rx="6"/>
  <text class="t-m" x="48" y="107" text-anchor="middle">INR</text>
  <rect class="chip" x="76" y="92" width="56" height="22" rx="6"/>
  <text class="t-m" x="104" y="107" text-anchor="middle">SNAD</text>
  <path class="line" d="M160,92 C196,92 186,46 206,46 L212,46" marker-end="url(#p1-a)"/>
  <path class="line" d="M160,92 C196,92 186,138 206,138 L212,138" marker-end="url(#p1-a)"/>
  <rect class="box-key" x="216" y="16" width="236" height="64" rx="10"/>
  <text class="t-h" x="232" y="40">Feature engineering</text>
  <text class="t-s" x="232" y="58">200+ features: transaction details,</text>
  <text class="t-s" x="232" y="74">behavioural and account signals</text>
  <rect class="box-mem" x="216" y="104" width="236" height="64" rx="10"/>
  <text class="t-h" x="232" y="128">Buyer note</text>
  <rect class="chip" x="316" y="115" width="38" height="18" rx="9"/>
  <text class="t-m" x="335" y="128" text-anchor="middle">SLM</text>
  <text class="t-s" x="232" y="146">rewrites the free-text note and</text>
  <text class="t-s" x="232" y="162">drops the ones with no value</text>
  <path class="line-key" d="M452,48 C476,48 470,92 480,92" marker-end="url(#p1-k)"/>
  <path class="line-alt" d="M452,136 C476,136 470,92 480,92" marker-end="url(#p1-k)"/>
  <rect class="box-key" x="484" y="56" width="140" height="72" rx="10"/>
  <text class="t-h" x="500" y="80">Embeddings</text>
  <rect class="chip" x="500" y="90" width="50" height="24" rx="6"/>
  <text class="t-m" x="525" y="106" text-anchor="middle">q_s</text>
  <rect class="chip" x="558" y="90" width="50" height="24" rx="6"/>
  <text class="t-m" x="583" y="106" text-anchor="middle">q_t</text>
  <path class="line" d="M554,132 L554,172 C554,182 548,186 538,186 L100,186 C92,186 88,190 88,198 L88,224" marker-end="url(#p1-a)"/>
  <text class="t-s" x="330" y="180" text-anchor="middle">query vectors</text>
  <text class="t-cap" x="10" y="214">RETRIEVE AND DECIDE</text>
  <rect class="box-key" x="10" y="228" width="156" height="98" rx="10"/>
  <text class="t-h" x="26" y="254">k-NN search</text>
  <text class="t-s" x="26" y="274">L2 on the feature vector,</text>
  <text class="t-s" x="26" y="290">similarity on the note vector,</text>
  <text class="t-s" x="26" y="306">over millions of past cases</text>
  <path class="line" d="M170,277 L192,277" marker-end="url(#p1-a)"/>
  <rect class="zone-key" x="196" y="228" width="166" height="98" rx="10"/>
  <text class="t-cap-key" x="212" y="252">TOP-K NEIGHBOURS</text>
  <text class="t-s" x="212" y="276">resolved cases and how</text>
  <text class="t-s" x="212" y="292">each one was decided,</text>
  <text class="t-s" x="212" y="308">weighted by recency</text>
  <path class="line" d="M366,277 L388,277" marker-end="url(#p1-a)"/>
  <rect class="box-key" x="392" y="228" width="170" height="98" rx="10"/>
  <text class="t-h" x="408" y="254">Local ensemble</text>
  <text class="t-s" x="408" y="274">LightGBM and XGBoost,</text>
  <text class="t-s" x="408" y="290">trained on the neighbours</text>
  <text class="t-s" x="408" y="306">at query time</text>
  <path class="line-key" d="M566,277 L588,277" marker-end="url(#p1-k)"/>
  <rect class="box-key" x="592" y="240" width="118" height="74" rx="10"/>
  <text class="t-h" x="651" y="272" text-anchor="middle">Resolution</text>
  <text class="t-s" x="651" y="292" text-anchor="middle">adjudication</text>
</svg>
</figure>

#### Case representation

I engineered 200+ features drawn from transaction details, behavioural signals, account signals and other data sources. On top of that I used the buyer's free-text note, which is often noisy, full of typos and sometimes outright spam. To get a cleaner embedding out of it, I used a Small Language Model to `1)` rewrite each note so that it keeps the facts, and `2)` filter out note text that carries no concrete value.

Each case therefore ends up with 2 vectors: a structured vector $q_s$ built from the engineered features, and a text embedding $q_t$ of the buyer note from a fine-tuned text embedding model.

#### Retrieval

A case is searched across millions of historical resolved cases, with L2 on the structured vector and similarity search on the note vector.

**Recency decay weighting.** An older dispute is usually less useful for adjudicating a new one, so each retrieved neighbour $i$ has its similarity score $s_i$ decayed exponentially by the number of days $\Delta t_i$ since it was resolved:

$$
w_i = s_i \cdot e^{-\lambda \Delta t_i}
$$

<figure class="dg">
<svg viewBox="0 0 720 196" role="img" aria-label="A decay curve. The weight given to a neighbour starts at 1 on the day it was resolved and falls off exponentially as the case gets older, so recent cases count for more.">
  <path class="rule" d="M90,24 L90,150 L650,150"/>
  <path class="line-key" d="M90,34 C210,96 330,128 650,144"/>
  <path class="rule-dash" d="M90,34 L650,34"/>
  <text class="t-s" x="80" y="38" text-anchor="end">1.0</text>
  <text class="t-s" x="80" y="154" text-anchor="end">0</text>
  <text class="t-s" x="48" y="92" text-anchor="middle" transform="rotate(-90 48 92)">weight</text>
  <text class="t-s" x="370" y="176" text-anchor="middle">days since the neighbour was resolved</text>
  <text class="t-s" x="232" y="68">recent cases count for more</text>
</svg>
</figure>

**Improving retrieval quality.** I also researched and applied clustering heuristics on past teammate domain knowledge, to refine which neighbours get selected and improve search relevance. These clusters condense knowledge from millions of past reasoning traces that teammates produced while they worked through dispute cases.

<figure class="dg">
<svg viewBox="0 0 720 164" role="img" aria-label="Millions of past teammate reasoning traces are condensed into clusters, which then refine which neighbours the search selects.">
  <defs>
    <marker id="p2-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="p2-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-key" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <rect class="box-mem" x="10" y="44" width="210" height="76" rx="10"/>
  <text class="t-h" x="26" y="70">Reasoning traces</text>
  <text class="t-s" x="26" y="92">millions of past cases worked</text>
  <text class="t-s" x="26" y="108">through by teammates</text>
  <path class="line" d="M224,82 L256,82" marker-end="url(#p2-a)"/>
  <text class="t-cap" x="340" y="28" text-anchor="middle">CLUSTERS</text>
  <circle class="chip" cx="320" cy="70" r="26"/>
  <circle class="chip" cx="364" cy="94" r="20"/>
  <circle class="chip" cx="318" cy="112" r="15"/>
  <path class="line-key" d="M392,82 L442,82" marker-end="url(#p2-k)"/>
  <rect class="box-key" x="446" y="44" width="264" height="76" rx="10"/>
  <text class="t-h" x="462" y="70">Better neighbour selection</text>
  <text class="t-s" x="462" y="92">the heuristics decide which retrieved</text>
  <text class="t-s" x="462" y="108">cases are actually relevant</text>
</svg>
</figure>

#### In-context learning

After retrieving the top $k$ candidates, I developed and trained an ensemble of classical ML models (LightGBM, XGBoost and others) on the retrieved candidates to produce the final decision. Nothing is fitted ahead of time for this step: the model is trained at query time on the neighbourhood of the case being decided, so it can be thought of as a test-time training, or in-context learning, approach.

#### Data engineering

INR cases are diverse and tend to contain many outliers, including high-risk disputes and disputes with unusually large amounts, which made them poor candidates for instant resolution. Through analysis and ablation testing, I set a threshold on the score from an online model and used it to filter these disputes out before retrieval. This kept the candidate pool clean and representative of the disputes seen at test time.

<figure class="dg">
<svg viewBox="0 0 720 182" role="img" aria-label="Before filtering, the candidate pool mixes ordinary INR cases with high-risk and unusually large outliers. After thresholding on an online model score, the outliers are removed and the pool is representative of the disputes seen at test time.">
  <defs>
    <marker id="p3-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <text class="t-cap" x="10" y="36">BEFORE</text>
  <text class="t-cap" x="10" y="130">AFTER</text>
  <rect class="chip" x="136" y="24" width="12" height="12" rx="2"/><rect class="chip" x="154" y="24" width="12" height="12" rx="2"/><rect class="tag" x="172" y="24" width="12" height="12" rx="2"/><rect class="chip" x="190" y="24" width="12" height="12" rx="2"/><rect class="chip" x="208" y="24" width="12" height="12" rx="2"/><rect class="chip" x="226" y="24" width="12" height="12" rx="2"/><rect class="tag" x="244" y="24" width="12" height="12" rx="2"/><rect class="chip" x="262" y="24" width="12" height="12" rx="2"/><rect class="chip" x="280" y="24" width="12" height="12" rx="2"/><rect class="chip" x="298" y="24" width="12" height="12" rx="2"/><rect class="chip" x="316" y="24" width="12" height="12" rx="2"/><rect class="tag" x="334" y="24" width="12" height="12" rx="2"/><rect class="chip" x="352" y="24" width="12" height="12" rx="2"/><rect class="chip" x="370" y="24" width="12" height="12" rx="2"/><rect class="chip" x="388" y="24" width="12" height="12" rx="2"/><rect class="chip" x="406" y="24" width="12" height="12" rx="2"/><rect class="tag" x="424" y="24" width="12" height="12" rx="2"/><rect class="chip" x="442" y="24" width="12" height="12" rx="2"/><rect class="chip" x="460" y="24" width="12" height="12" rx="2"/><rect class="chip" x="478" y="24" width="12" height="12" rx="2"/><rect class="tag" x="496" y="24" width="12" height="12" rx="2"/><rect class="chip" x="514" y="24" width="12" height="12" rx="2"/><rect class="chip" x="532" y="24" width="12" height="12" rx="2"/><rect class="chip" x="550" y="24" width="12" height="12" rx="2"/>
  <rect class="tag" x="596" y="18" width="14" height="14" rx="3"/>
  <text class="t-s" x="618" y="34">outliers</text>
  <path class="line" d="M350,48 L350,76" marker-end="url(#p3-a)"/>
  <text class="t-s" x="366" y="68">threshold on the online model score</text>
  <rect class="chip" x="136" y="118" width="12" height="12" rx="2"/><rect class="chip" x="154" y="118" width="12" height="12" rx="2"/><rect class="box-ghost" x="172" y="118" width="12" height="12" rx="2"/><rect class="chip" x="190" y="118" width="12" height="12" rx="2"/><rect class="chip" x="208" y="118" width="12" height="12" rx="2"/><rect class="chip" x="226" y="118" width="12" height="12" rx="2"/><rect class="box-ghost" x="244" y="118" width="12" height="12" rx="2"/><rect class="chip" x="262" y="118" width="12" height="12" rx="2"/><rect class="chip" x="280" y="118" width="12" height="12" rx="2"/><rect class="chip" x="298" y="118" width="12" height="12" rx="2"/><rect class="chip" x="316" y="118" width="12" height="12" rx="2"/><rect class="box-ghost" x="334" y="118" width="12" height="12" rx="2"/><rect class="chip" x="352" y="118" width="12" height="12" rx="2"/><rect class="chip" x="370" y="118" width="12" height="12" rx="2"/><rect class="chip" x="388" y="118" width="12" height="12" rx="2"/><rect class="chip" x="406" y="118" width="12" height="12" rx="2"/><rect class="box-ghost" x="424" y="118" width="12" height="12" rx="2"/><rect class="chip" x="442" y="118" width="12" height="12" rx="2"/><rect class="chip" x="460" y="118" width="12" height="12" rx="2"/><rect class="chip" x="478" y="118" width="12" height="12" rx="2"/><rect class="box-ghost" x="496" y="118" width="12" height="12" rx="2"/><rect class="chip" x="514" y="118" width="12" height="12" rx="2"/><rect class="chip" x="532" y="118" width="12" height="12" rx="2"/><rect class="chip" x="550" y="118" width="12" height="12" rx="2"/>
  <text class="t-s" x="350" y="166" text-anchor="middle">a cleaner pool, representative of what is seen at test time</text>
</svg>
</figure>

#### Results

<figure class="dg">
<svg viewBox="0 0 720 140" role="img" aria-label="Results. Over 90 percent precision, at an operating point of over 10 percent, with coverage of online cases up about 2.5 times.">
  <path class="rule" d="M240,18 L240,122"/>
  <path class="rule" d="M480,18 L480,122"/>
  <text class="t-num" x="120" y="60" text-anchor="middle">90+%</text>
  <text class="t-s" x="120" y="90" text-anchor="middle">precision</text>
  <text class="t-num" x="360" y="60" text-anchor="middle">10+%</text>
  <text class="t-s" x="360" y="90" text-anchor="middle">operating point</text>
  <text class="t-num" x="600" y="60" text-anchor="middle"><tspan style="font-size:13px">▲</tspan> ~2.5×</text>
  <text class="t-s" x="600" y="90" text-anchor="middle">coverage of online cases</text>
</svg>
</figure>

The system reached 90+% precision at an operating point of 10+%, while keeping the cost per case very low. As a result, the improvements increased coverage of online cases by about 2.5x, reaching cases that the existing instant resolution solution could not handle.

### Agents for parcel case validation

**Goal:** given a dispute case that relates to parcel shipping, we needed to validate the shipping address and determine the parcel's tracking status, so that the review process has more context to work with.

<figure class="dg">
<svg viewBox="0 0 720 286" role="img" aria-label="A parcel dispute goes to a routing agent, which uses carrier statistics such as CAPTCHA rate, anti-bot measures, page layout and responsiveness to choose between the internal carrier API and a browser agent. Either path returns the tracking status and address. When a path fails, the outcome feeds back into the routing agent.">
  <defs>
    <marker id="p4-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="p4-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-key" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="p4-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-mem" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <rect class="box-mem" x="186" y="16" width="252" height="72" rx="10"/>
  <text class="t-h" x="202" y="42">Carrier statistics</text>
  <text class="t-s" x="202" y="62">CAPTCHA rate, anti-bot measures,</text>
  <text class="t-s" x="202" y="78">page layout and responsiveness</text>
  <path class="line-mem" d="M266,92 L266,120" marker-end="url(#p4-m)"/>
  <rect class="box" x="10" y="124" width="144" height="66" rx="10"/>
  <text class="t-h" x="26" y="150">Parcel dispute</text>
  <text class="t-s" x="26" y="172">needs a tracking status</text>
  <path class="line" d="M158,157 L182,157" marker-end="url(#p4-a)"/>
  <rect class="box-key" x="186" y="124" width="160" height="66" rx="10"/>
  <text class="t-h" x="202" y="150">Routing agent</text>
  <text class="t-s" x="202" y="172">picks the path per case</text>
  <path class="line" d="M350,146 C378,146 372,88 392,88 L398,88" marker-end="url(#p4-a)"/>
  <text class="t-s" x="356" y="134">covered</text>
  <path class="line" d="M350,168 C378,168 372,226 392,226 L398,226" marker-end="url(#p4-a)"/>
  <text class="t-s" x="356" y="186">not covered</text>
  <rect class="box" x="402" y="60" width="180" height="56" rx="10"/>
  <text class="t-h" x="418" y="84">Carrier API</text>
  <text class="t-s" x="418" y="104">internal, fastest when it works</text>
  <rect class="box" x="402" y="198" width="180" height="56" rx="10"/>
  <text class="t-h" x="418" y="222">Browser agent</text>
  <text class="t-s" x="418" y="242">reads the carrier's tracking page</text>
  <path class="line-key" d="M586,88 C606,88 600,150 614,150" marker-end="url(#p4-k)"/>
  <path class="line-key" d="M586,226 C606,226 600,166 614,166" marker-end="url(#p4-k)"/>
  <rect class="box-key" x="618" y="124" width="92" height="66" rx="10"/>
  <text class="t-s" x="664" y="150" text-anchor="middle">tracking</text>
  <text class="t-s" x="664" y="166" text-anchor="middle">status and</text>
  <text class="t-s" x="664" y="182" text-anchor="middle">address</text>
  <path class="line-mem" d="M664,194 L664,266 C670,274 664,278 654,278 L282,278 C274,278 270,274 270,266 L270,194" marker-end="url(#p4-m)"/>
  <text class="t-s" x="470" y="272" text-anchor="middle">a failed path feeds back into the routing agent</text>
</svg>
</figure>

**Routing agent.** I worked on a routing agent that decides how to fetch the tracking status for a given case, choosing between an internal carrier API and the browser agent. The problem was that the API could not cover certain carriers, and the browser agent could not operate on some carriers either, so both paths are needed to get decent coverage.

To make the routing work, I proposed using historical dispute data to engineer and derive carrier statistics and heuristics (CAPTCHA occurrences, anti-bot measures, page responsiveness, page layouts, and so on), so that each case is routed to the path that has worked most reliably for it.

**Tool orchestration.** When a case is routed to the browser path, a browser tool use is orchestrated to navigate the carrier's site, read the tracking page, and extract the delivery status and address.

**Self-learning.** When a routing decision turns out to be wrong, for example the chosen path fails to return a valid status, that outcome is fed back into the routing agent so future routing improves without manual tuning.

#### Results

<figure class="dg">
<svg viewBox="0 0 720 140" role="img" aria-label="Results. Over 75 percent overall accuracy, processing over 17 thousand parcel shipping disputes weekly.">
  <path class="rule" d="M360,18 L360,122"/>
  <text class="t-num" x="180" y="60" text-anchor="middle">75+%</text>
  <text class="t-s" x="180" y="90" text-anchor="middle">overall accuracy</text>
  <text class="t-num" x="540" y="60" text-anchor="middle">17k+</text>
  <text class="t-s" x="540" y="90" text-anchor="middle">parcel disputes processed weekly</text>
</svg>
</figure>

The system achieved an overall accuracy of 75+%, with the capability to process up to 17k+ parcel shipping disputes weekly, which alleviates a lot of manual and repetitive work. The framework would also be extended to other domains beyond disputes, which strengthens its utility further.
