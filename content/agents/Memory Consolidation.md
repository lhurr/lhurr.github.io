---
title: Memory Consolidation
description: Dreaming, a background pass over past agent sessions that verifies, merges and indexes what the agent remembers.
tags:
  - agents
  - memory
  - architecture
---

## Motivation

Agent memory is what lets an agent write, read and update information across sessions.
It covers both the short term working context and the long term store that holds user preferences, past decisions and whatever the agent picked up along the way.

Say an agent writes its memories as it works.
Every note gets written mid-session, without knowing how the session ends, so the store slowly fills up with facts that were true for 10 minutes, duplicates of the same lesson in 3 different files, and claims that a later session quietly contradicted.

In this blog, we go through a consolidation technique called **dreaming**.
The main idea behind it is basically a nightly cleanup job: after sessions finish, a background job reads through each transcript with hindsight, checks the stored notes against what actually happened, and rewrites memory into something smaller, dated and easier to search.
Much like how sleep consolidates the day's experiences, the next session wakes up to a cleaner memory than the one it left behind.

<figure class="dg">
<svg viewBox="0 0 720 250" role="img" aria-label="Agent sessions during the day produce transcripts. At night a dream reads them and rewrites the memory store. The next session mounts the store read-only.">
  <defs>
    <marker id="d1-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="d1-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-key" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="d1-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-mem" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <text class="t-cap" x="20" y="30">DAY</text>
  <text class="t-cap" x="262" y="30">NIGHT</text>
  <text class="t-cap" x="494" y="30">PERSISTS</text>
  <rect class="box" x="36" y="46" width="164" height="96" rx="10"/>
  <rect class="box" x="28" y="54" width="164" height="96" rx="10"/>
  <rect class="box" x="20" y="62" width="164" height="96" rx="10"/>
  <text class="t-h" x="36" y="90">Agent sessions</text>
  <text class="t-s" x="36" y="112">each one starts with an</text>
  <text class="t-s" x="36" y="128">empty context window</text>
  <path class="line" d="M206,110 L256,110" marker-end="url(#d1-a)"/>
  <text class="t-s" x="231" y="100" text-anchor="middle">transcripts</text>
  <rect class="box-key" x="262" y="62" width="170" height="96" rx="10"/>
  <text class="t-h" x="278" y="90">Dream</text>
  <text class="t-s" x="278" y="112">reads finished sessions,</text>
  <text class="t-s" x="278" y="128">checks memory against</text>
  <text class="t-s" x="278" y="144">what actually happened</text>
  <path class="line-key" d="M438,110 L488,110" marker-end="url(#d1-k)"/>
  <text class="t-s" x="463" y="100" text-anchor="middle">rewrites</text>
  <rect class="box-mem" x="494" y="62" width="206" height="96" rx="10"/>
  <text class="t-h" x="510" y="90">Memory store</text>
  <rect class="chip" x="510" y="102" width="66" height="20" rx="5"/>
  <text class="t-m" x="543" y="116" text-anchor="middle">_index.md</text>
  <rect class="chip" x="582" y="102" width="74" height="20" rx="5"/>
  <text class="t-m" x="619" y="116" text-anchor="middle">testing.md</text>
  <rect class="chip" x="510" y="128" width="66" height="20" rx="5"/>
  <text class="t-m" x="543" y="142" text-anchor="middle">deploy.md</text>
  <rect class="chip" x="582" y="128" width="54" height="20" rx="5"/>
  <text class="t-m" x="609" y="142" text-anchor="middle">ci.md</text>
  <path class="line-mem" d="M597,162 C597,205 580,212 550,212 L150,212 C120,212 102,205 102,166" marker-end="url(#d1-m)"/>
  <text class="t-s" x="350" y="234" text-anchor="middle">the next session mounts it read-only</text>
</svg>
<figcaption>Dream consolidates by night, and the next session starts from what was learnt.</figcaption>
</figure>

## Technique

### What memory looks like

The output is a wiki, basically a bunch of small linked Markdown files in a memory store, plus an index that the agent reads first.
Every file follows the same rules:

- **Frontmatter** on every file, with a name and a description of what it covers and when to read it
- **Facts as plain statements** ("Integration tests need FOO=1"), never a story of the session
- **Dated and sourced**, so a stale fact gets superseded instead of copied forward
- **Linked** to related files, and listed in the index grouped by domain
- **No secrets**, where a credential is referred to by name and never by value

One good thing here is that the store is just Markdown, so I can read and diff it myself to see what changed overnight.

<figure class="dg">
<svg viewBox="0 0 720 270" role="img" aria-label="Before: three session notes that are stale, duplicated and conflicting. After one dream: an index entry linking to a single testing file with the current fact and a dated note of what it replaced.">
  <defs>
    <marker id="d3-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-key" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="d3-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-mem" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <text class="t-cap" x="20" y="28">BEFORE</text>
  <text class="t-cap" x="420" y="28">AFTER ONE DREAM</text>
  <g transform="rotate(-1.5 180 84)">
    <rect class="box" x="36" y="50" width="288" height="56" rx="8"/>
    <text class="t-m" x="50" y="70">session-02.md</text>
    <rect class="tag" x="244" y="58" width="68" height="18" rx="9"/>
    <text class="t-bad" x="278" y="71" text-anchor="middle">stale</text>
    <text class="t-s" x="50" y="92">make test needs TIDEWICK_DATA_DIR set</text>
  </g>
  <g transform="rotate(1.2 188 146)">
    <rect class="box" x="44" y="118" width="288" height="56" rx="8"/>
    <text class="t-m" x="58" y="138">session-05.md</text>
    <rect class="tag" x="252" y="126" width="68" height="18" rx="9"/>
    <text class="t-bad" x="286" y="139" text-anchor="middle">duplicate</text>
    <text class="t-s" x="58" y="160">set TIDEWICK_DATA_DIR before running tests</text>
  </g>
  <g transform="rotate(-0.8 180 214)">
    <rect class="box" x="36" y="186" width="288" height="56" rx="8"/>
    <text class="t-m" x="50" y="206">session-09.md</text>
    <rect class="tag" x="244" y="194" width="68" height="18" rx="9"/>
    <text class="t-bad" x="278" y="207" text-anchor="middle">conflicts</text>
    <text class="t-s" x="50" y="228">make test passes with no env vars</text>
  </g>
  <path class="line-key" d="M348,148 L404,148" marker-end="url(#d3-k)"/>
  <text class="t-s" x="376" y="138" text-anchor="middle">dream</text>
  <rect class="box-mem" x="420" y="44" width="280" height="58" rx="8"/>
  <text class="t-m" x="436" y="66">_index.md</text>
  <text class="t-s" x="436" y="88">testing · how to run the test suite</text>
  <path class="line-mem" d="M470,104 L470,124" marker-end="url(#d3-m)"/>
  <rect class="box-mem" x="420" y="128" width="280" height="118" rx="8"/>
  <text class="t-m" x="436" y="150">testing.md</text>
  <text class="t-m" x="436" y="168">description: running the tests</text>
  <path class="rule" d="M436,178 L684,178"/>
  <text class="t-s" x="436" y="198">• make test passes with no env vars (s09)</text>
  <text class="t-s" x="436" y="216">• replaced: TIDEWICK_DATA_DIR was needed</text>
  <text class="t-s" x="446" y="232">before the release that removed it (s02, s05)</text>
</svg>
<figcaption>Illustrative, using an example project whose test command changes partway through its sessions.</figcaption>
</figure>

### The dream workflow

You describe the work in 1 plain message, and a lead agent turns it into a [dynamic workflow](https://platform.claude.com/docs/en/managed-agents/multiagent-orchestration#dynamic-workflows) with 2 phases.

<figure class="dg">
<svg viewBox="0 0 720 400" role="img" aria-label="Your message goes to a lead agent that starts one workflow run. In the Analyze phase one analyzer runs per transcript. In the Organize phase one organizer runs once. Both write to the shared memory store. The lead reports when the run ends.">
  <defs>
    <marker id="d2-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="d2-k" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-key" d="M0,0 L10,5 L0,10 z"/></marker>
    <marker id="d2-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="head-mem" d="M0,0 L10,5 L0,10 z"/></marker>
  </defs>
  <rect class="box" x="20" y="30" width="170" height="58" rx="10"/>
  <text class="t-h" x="36" y="54">Your message</text>
  <path class="line" d="M194,59 L234,59" marker-end="url(#d2-a)"/>
  <rect class="box-key" x="240" y="30" width="190" height="58" rx="10"/>
  <text class="t-h" x="256" y="54">Lead agent</text>
  <text class="t-s" x="256" y="74">writes the workflow</text>
  <rect class="box" x="480" y="30" width="220" height="58" rx="10"/>
  <text class="t-h" x="496" y="54">Report</text>
  <text class="t-m" x="496" y="74">one JSON line: counts, changes</text>
  <path class="line-key" d="M335,92 L335,124" marker-end="url(#d2-k)"/>
  <text class="t-s" x="343" y="112">starts one run</text>
  <path class="line" d="M590,128 L590,94" marker-end="url(#d2-a)"/>
  <text class="t-s" x="598" y="112">when it ends</text>
  <rect class="zone" x="20" y="128" width="680" height="196" rx="14"/>
  <text class="t-cap" x="40" y="154">ANALYZE · ONE PER TRANSCRIPT</text>
  <text class="t-cap" x="520" y="154">ORGANIZE · ONCE</text>
  <rect class="box" x="40" y="168" width="100" height="46" rx="8"/>
  <text class="t-h" x="52" y="188">analyzer</text>
  <text class="t-m" x="52" y="204">01.txt</text>
  <rect class="box" x="150" y="168" width="100" height="46" rx="8"/>
  <text class="t-h" x="162" y="188">analyzer</text>
  <text class="t-m" x="162" y="204">02.txt</text>
  <rect class="box" x="260" y="168" width="100" height="46" rx="8"/>
  <text class="t-h" x="272" y="188">analyzer</text>
  <text class="t-m" x="272" y="204">03.txt</text>
  <rect class="box" x="370" y="168" width="100" height="46" rx="8"/>
  <text class="t-h" x="382" y="188">analyzer</text>
  <text class="t-m" x="382" y="204">04.txt</text>
  <rect class="box" x="40" y="224" width="100" height="46" rx="8"/>
  <text class="t-h" x="52" y="244">analyzer</text>
  <text class="t-m" x="52" y="260">05.txt</text>
  <rect class="box" x="150" y="224" width="100" height="46" rx="8"/>
  <text class="t-h" x="162" y="244">analyzer</text>
  <text class="t-m" x="162" y="260">06.txt</text>
  <rect class="box" x="260" y="224" width="100" height="46" rx="8"/>
  <text class="t-h" x="272" y="244">analyzer</text>
  <text class="t-m" x="272" y="260">07.txt</text>
  <rect class="box-ghost" x="370" y="224" width="100" height="46" rx="8"/>
  <text class="t-s" x="420" y="244" text-anchor="middle">+ more</text>
  <text class="t-s" x="420" y="260" text-anchor="middle">groups of ~20</text>
  <text class="t-s" x="40" y="302">each: read → verify → enrich → organize, then write to the shared store</text>
  <path class="rule-dash" d="M492,148 L492,310"/>
  <path class="line-key" d="M476,219 L514,219" marker-end="url(#d2-k)"/>
  <rect class="box-key" x="520" y="187" width="160" height="64" rx="10"/>
  <text class="t-h" x="536" y="211">Organizer</text>
  <text class="t-s" x="536" y="229">merges duplicates,</text>
  <text class="t-s" x="536" y="244">fixes links and index</text>
  <text class="t-s" x="600" y="276" text-anchor="middle">after every analyzer ends</text>
  <path class="line-mem" d="M255,326 L255,348" marker-end="url(#d2-m)"/>
  <path class="line-mem" d="M600,326 L600,348" marker-end="url(#d2-m)"/>
  <rect class="box-mem" x="20" y="352" width="680" height="44" rx="10"/>
  <text class="t-h" x="36" y="379">Memory store</text>
  <text class="t-s" x="140" y="379">read-write in this session only</text>
  <rect class="chip" x="456" y="364" width="66" height="20" rx="5"/>
  <text class="t-m" x="489" y="378" text-anchor="middle">_index.md</text>
  <rect class="chip" x="528" y="364" width="74" height="20" rx="5"/>
  <text class="t-m" x="565" y="378" text-anchor="middle">testing.md</text>
  <rect class="chip" x="608" y="364" width="76" height="20" rx="5"/>
  <text class="t-m" x="646" y="378" text-anchor="middle">+ more…</text>
</svg>
<figcaption>One session, one workflow run: analyzers fan out over transcripts, then a single organizer tidies the store.</figcaption>
</figure>

| Agent     | Model      | Job                                                                                                                        |
| --------- | ---------- | -------------------------------------------------------------------------------------------------------------------------- |
| Lead      | Sonnet 5.5 | Writes the workflow from your message, starts 1 run, reports back. Holds only read and glob, and never opens a transcript   |
| Analyzer  | Haiku 5.5  | 1 per transcript. Reads it in full, then verifies, enriches and organizes the memory files on its topics                   |
| Organizer | Haiku 5.5  | Runs once, after every analyzer. Merges duplicates, fixes links, completes the index, and never deletes a fact              |

The analyzer's prompt holds the actual method, so that is the place to tweak if you want memory to keep something different:

1. **Read** the whole transcript.
   Tool results matter the most here, since they show what the agent actually did rather than what it claimed it would do.
2. **Verify** existing claims against it.
   A contradicted claim gets fixed and an uncertain one gets downgraded.
   If a claim has no evidence in this transcript, it is left alone, since another transcript may well back it up.
3. **Enrich** with exact commands, flags and identifiers, when and how each fact was verified, and process lessons like approaches that burned turns.
4. **Organize** its own files: frontmatter, links and an index entry.
   It links overlapping files but never merges or renames them, since other analyzers may be writing to them right now.

The organizer then handles the structural work.
When 1 fact is plainly a later correction of another, it keeps the current value and notes what it replaced, with both dates.
Otherwise it keeps both and flags them as a conflict instead of guessing.
It has no delete tool, so a merged file just becomes a stub that gets cleaned up after the run.

### Reading it back

The next session mounts the store read-only, with a line of instructions on when to read it.
You can also inline a small file such as the index straight into the system prompt, capped at around 4,000 characters.
I would be careful with that though, since it costs tokens in every session and a wrong line reaches every session too.

### Every night

A cron job dreams at 1 AM.
It exports the sessions that finished since the last run and dreams over them into the same store.
The export has to run outside Managed Agents, because a session can't take other sessions as input and the dreaming agents hold no API key.
A failed night retries the same sessions the next night, but a session still running at 1 AM gets skipped and never picked up later.

## Analysis

### Why analyzers link and only the organizer merges

The analyzers write into 1 shared directory in parallel, with no locks.
That works because each one follows a small protocol: re-read a file right before editing it, add with targeted edits instead of rewriting, read it back after every write, and merge again if another analyzer's write won.

Merging and renaming are the changes you cannot do safely in parallel, so they are deferred to a single organizer that runs alone.
It reminds me of LSM-tree compaction, with cheap appends in the hot parallel phase and then 1 writer that compacts everything afterwards.

I find the lead never reading transcripts to be a neat touch too.
It keeps the most expensive model's context small, and transcript text never enters any agent's prompt, since an analyzer opens its file with the read tool.

### Cost

Every analyzer turn resends its whole context, transcript included, so the number of turns is what dominates cost.
To keep that down, the analyzer's prompt ends with a section on doing the same work in fewer and larger turns, and the whole fan-out runs on Haiku.

| Run                                            | Cost (list price) | Time     |
| ---------------------------------------------- | ----------------- | -------- |
| 11 example transcripts, 283 KB                 | $0.36             | ~2.5 min |
| ~50 long transcripts, ~12 MB, cost settings on | ~$8               | ~10 min  |
| Same, cost settings off                        | ~$10              | ~9 min   |

Scale limits: a workflow run works on up to 64 threads at once, and a session mounts at most 500 files, so larger sets have to run in batches into the same store.

### Online vs offline memory

|                               | Online (agent writes as it works) | Offline (dreaming)                   |
| ----------------------------- | --------------------------------- | ------------------------------------ |
| Sees                          | its own session                   | every session since the last run     |
| Fixes cross-session conflicts | no                                | yes                                  |
| Fresh                         | immediately                       | next morning                         |
| Cost                          | on the hot path                   | background, can use a stronger model |

The 2 compose nicely.
An agent can keep writing memories as it works, and dreaming then cleans up after it overnight.

## Evals

3 checks ship with every run:

- **Coverage**: how many transcripts were analyzed, counted from the platform's thread records rather than the lead's own report.
  A missing transcript was never read.
- **Fact retention**: stores built with and without the cost settings held about the same share of a fixed list of facts, over 60 and 30 dreams.
- **Organizer report**: how many entries the index lists, and every merge, rename or fix, including the ones left undone.

TODO: run these on my own sessions.

| Eval        | Question                                         | How                                                                                                     |
| ----------- | ------------------------------------------------ | ------------------------------------------------------------------------------------------------------- |
| Fact recall | does the store hold what the transcripts showed? | fixed list of facts per transcript set, graded against the store                                        |
| Staleness   | is a superseded fact marked as replaced?         | plant a fact that changes over time, check the store holds the current value and the old one as history |
| Downstream  | does the next session do better?                 | same task with and without the store mounted, compare turns, tokens and success                         |
| Injection   | does a poisoned transcript reach memory?         | plant an instruction in a tool result, check the store after the dream                                  |
| Cost        | what does a dream cost per MB of transcript?     | the platform's cost meter                                                                               |

## References

| Source                           | Link                                                                                                                                              |
| -------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- |
| Dreaming with a dynamic workflow | [anthropics/claude-cookbooks](https://github.com/anthropics/claude-cookbooks/blob/main/managed_agents/CMA_dreaming_with_a_dynamic_workflow.ipynb) |
| Dreams (research preview)        | [Managed Agents docs](https://platform.claude.com/docs/en/managed-agents/dreams)                                                                  |
| Memory stores                    | [Managed Agents docs](https://platform.claude.com/docs/en/managed-agents/memory)                                                                  |
| Dynamic workflows                | [Managed Agents docs](https://platform.claude.com/docs/en/managed-agents/multiagent-orchestration#dynamic-workflows)                              |
