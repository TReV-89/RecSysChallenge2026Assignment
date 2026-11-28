# Full-agent evaluation report: Qwen3 1.7B, 50 sessions × 2 turns

## Executive summary

This run evaluated the full conversational recommendation pipeline on 50 sampled
public-test sessions, using the first two turns from each session (100 turns in
total). The recommendation agent used local `qwen3:1.7b` through Ollama, the
official training-split culture adapter, population-centered user-to-user
similarity, and the full catalog. The LLM judge was disabled.

The run achieved **nDCG@20 = 0.0369** with a session-bootstrap 95% confidence
interval of **[0.0043, 0.0815]**. This point estimate is higher than both the
retrieval-only text result (`0.0235`) and the fixed all-source result (`0.0209`),
but the protocols and sample sizes differ and the full-agent interval is wide.
The result therefore suggests that agent-controlled retrieval and ranking may be
useful, but it does **not** establish a statistically reliable improvement over
the retrieval ablations.

Operationally, all 100 turns completed with checkpointing and resumability.
However, only 74 responses completed in native Ollama mode; 26 used an explicitly
allowed deterministic recovery. This is the clearest system-reliability issue
exposed by the run.

## Evaluation configuration

| Setting | Value |
| --- | --- |
| Dataset | `talkpl-ai/TalkPlayData-Challenge-Dataset`, sampled public test split |
| Sessions / turns | 50 sessions, first 2 turns each, 100 turns total |
| Seed | 42 |
| Protocol | Teacher-forced prior turns; no future answers, hidden thoughts, goals, or specificity labels |
| Agent model | `qwen3:1.7b` through local Ollama |
| Embeddings | `Qwen/Qwen3-Embedding-0.6B` |
| Catalog | 47,071 official tracks; 46,579 indexed (98.95%) |
| Target coverage | 0 evaluated targets missing from the searchable index |
| Candidate count | 12 per retrieval tool |
| CF configuration | Official training-split culture adapter; population-centered similarity |
| Explanation provider | Same local Qwen model |
| LLM judge | Disabled |
| Provider fallback | Disabled |
| Allowed recovery | Deterministic ranking after successful retrieval and catalog-grounded template explanations |

The exact reproducibility metadata is stored in
[`manifest.json`](data/evaluations/workI-ollama-qwen3-1.7b-50x2-v4/manifest.json),
and the final metrics are stored in
[`scores.json`](data/evaluations/workI-ollama-qwen3-1.7b-50x2-v4/scores.json).

## Results

| Metric | Result |
| --- | ---: |
| nDCG@1 | 0.0200 |
| nDCG@10 | 0.0369 |
| **nDCG@20** | **0.0369** |
| nDCG@20 session-bootstrap 95% CI | [0.0043, 0.0815] |
| Catalog diversity | 0.0147 |
| Unique recommended tracks | 693 |
| Lexical diversity (Distinct-2) | 0.6171 |
| Weighted non-judge subtotal | 0.08165 / 0.70 |
| Full composite | Not computed |

### Results by conversation turn

| Turn | nDCG@1 | nDCG@10 | nDCG@20 |
| --- | ---: | ---: | ---: |
| Turn 1 | 0.0200 | 0.0539 | 0.0539 |
| Turn 2 | 0.0200 | 0.0200 | 0.0200 |

Turn 1 was substantially stronger than turn 2 at ranks 10 and 20. With only 50
observations per position, this should be treated as a diagnostic signal rather
than a final conclusion. It may indicate weaker handling of conversational
refinements, history, exclusions, or second-turn tool selection.

### Reliability and runtime

| Diagnostic | Result |
| --- | ---: |
| Native Ollama responses | 74 / 100 |
| Deterministic-recovery responses | 26 / 100 |
| Explanation-template notices | 18 |
| Missing final ranking notices | 9 |
| Turns with zero recommendations | 2 |
| Average recommendations per turn | 8.53 |
| Mean generation time per turn | 184.3 seconds |
| Median generation time per turn | 146.6 seconds |
| Minimum / maximum generation time | 11.0 / 1,298.0 seconds |

Notice counts can overlap within one response, so they do not sum directly to
the 26 recovery-mode turns. Several runs also encountered `GraphRecursionError`
before succeeding on retry. Checkpointing prevented loss of completed work, but
the retries show that the 1.7B model is not consistently reliable as a ReAct
controller.

## Comparison with the retrieval ablations

The repository's [retrieval ablation](RETRIEVAL_ABLATION_RESULTS.md) used 100 sessions and all eight turns per
session (800 turns). It fixed the retrieval source for every request and did not
call an LLM. The present run used 50 sessions, only the first two turns (100
turns), and allowed the LLM to choose retrieval tools. The following table is
therefore informative but **not a matched experimental comparison**.

| System | Turns | nDCG@1 | nDCG@10 | nDCG@20 | Catalog diversity | Unique tracks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full Qwen agent (this run) | 100 | 0.0200 | 0.0369 | **0.0369** | 0.0147 | 693 |
| Text retrieval only | 800 | 0.0113 | 0.0216 | **0.0235** | 0.1255 | 5,909 |
| User-to-item only | 800 | 0.0013 | 0.0039 | **0.0045** | 0.0208 | 980 |
| User-to-user only | 800 | 0.0000 | 0.0018 | **0.0028** | 0.0047 | 221 |
| Text + user-to-user + user-to-item | 800 | 0.0088 | 0.0189 | **0.0209** | 0.0893 | 4,202 |

### Highlights

1. **The full-agent point estimate is encouraging.** Its nDCG@20 is 0.0134
   higher than text-only and 0.0160 higher than fixed all-source retrieval.
   This is consistent with the possibility that selective tool use is better
   than blindly fusing every source.
2. **The evidence is not strong enough to claim an improvement.** The full-agent
   95% interval, [0.0043, 0.0815], overlaps the retrieval-only results broadly.
   The smaller sample and different turn scope are major confounders.
3. **The agent preserved a relatively broad footprint per opportunity.** It
   produced 693 unique tracks over 100 turns (6.93 unique tracks per turn),
   compared with 7.39 for text-only and 5.25 for fixed all-source retrieval.
   Unique-tracks-per-turn is only a diagnostic—not an official metric—but it
   suggests the agent did not collapse entirely into the narrow CF pools.
4. **The retrieval ablation still shows that text carries most standalone
   signal.** User-to-item and especially user-to-user remain weak in isolation.
   Because this run did not persist per-turn tool-call/source attribution, its
   higher point estimate cannot be credited to the improved user-to-user tool,
   the culture adapter, text selection, or another component.
5. **Population centering is not proven to be the cause.** The separate
   user-to-user comparison found only +0.000300 nDCG@20 for centered cosine over
   ordinary cosine, with a confidence interval crossing zero. This full-agent
   run uses centering, but it has no matched full-agent cosine control. See the
   [CF profile evaluation handoff](CF_PROFILE_EVAL_HANDOFF.md) for that experiment.
6. **Second-turn quality deserves attention.** nDCG@20 fell from 0.0539 on the
   first turn to 0.0200 on the second. Improving conversational follow-up may
   offer more value than adding another retrieval source.

## Limitations

1. **Small and restricted sample.** Only 50 sessions and 100 turns were tested,
   versus 1,000 sessions and 8,000 turns in the complete public test split. Only
   the first two turns were included.
2. **Unmatched ablation comparison.** The retrieval ablations use 100 sessions,
   eight turns, and fixed routes. Differences cannot be attributed causally to
   LLM tool selection or any individual retrieval component.
3. **Wide uncertainty.** The nDCG@20 confidence interval is wider than the point
   estimate and includes values below and well above the ablation results.
4. **High deterministic-recovery rate.** Twenty-six percent of responses did
   not complete entirely through the intended LLM path. Deterministic ranking
   is valid system behavior after retrieval, but the rate indicates weak tool
   adherence from the 1.7B controller.
5. **Retries after recursion failures.** Failed turns were retried from their
   checkpoint until they completed. This is operationally robust, but it means
   the reported run measures a retry-capable system rather than strict
   single-attempt reliability.
6. **Explanation metric contamination.** Eighteen explanation generations used
   catalog-grounded templates. Consequently, lexical diversity reflects a mix
   of Qwen output and templates and should not be interpreted as pure model
   language diversity.
7. **No LLM-as-a-Judge result.** Personalization and explanation quality were
   not scored. The non-judge subtotal is out of 0.70 and cannot be compared with
   a complete composite score.
8. **Variable recommendation-list length.** The system returned an average of
   8.53 recommendations and returned none on two turns. Although nDCG@20 handles
   shorter lists, fewer candidates reduce the opportunity to retrieve the one
   relevant track.
9. **Catalog indexing is not perfectly complete.** The index covers 46,579 of
   47,071 catalog tracks, although none of the 100 ground-truth targets in this
   sample were missing.
10. **No tool/source attribution in the checkpoint.** The output records final
    tracks and notices but not which retrieval tools supplied each candidate.
    The run therefore cannot quantify how much text, user-to-user, user-to-item,
    or item-to-item retrieval contributed.

## Recommended next experiments

1. **Run matched retrieval controls on the exact 50-session, two-turn input
   snapshot:** text-only, all-source, text + user-to-item, and text +
   user-to-user. This is the minimum needed for a defensible agent-versus-fixed
   retrieval comparison.
2. **Persist tool calls and candidate provenance per turn.** Report tool-use
   frequency, per-source candidate contribution, and source-specific hit rates.
3. **Strengthen controller reliability.** Make deterministic ranking the normal
   graph terminal after retrieval rather than relying on the 1.7B model to call
   `rank_tracks`, and bound repeated retrieval calls before recursion failure.
4. **Investigate second-turn degradation.** Compare first- and second-turn tool
   selection, exclusions, history reconstruction, candidate counts, and target
   coverage.
5. **Run a matched larger-controller experiment.** Use the same 50 sessions,
   two turns, seed, and retrieval settings with the intended Groq model. This
   would separate retrieval quality from limitations of `qwen3:1.7b`.
6. **Evaluate explanation quality separately.** Run a judge only after retrieval
   is fixed, report the template-fallback rate, and avoid presenting mixed
   template/model lexical diversity as a pure generation score.

## Overall conclusion

The system demonstrates a useful full-pipeline recommendation signal and a
promising nDCG@20 point estimate relative to the retrieval ablations. It also
shows strong operational resilience: checkpoints preserved progress through
long local inference, process interruptions, and recursion failures. The main
weakness is controller reliability, not basic checkpointing or target coverage.

The current evidence does not show that the improved user-to-user mechanism is
responsible for the result. Retrieval-only evidence continues to favor text,
while the full-agent result suggests that selective orchestration may outperform
fixed fusion. A matched two-turn ablation with tool/source logging is the next
necessary step before claiming a genuine recommendation-quality improvement.
