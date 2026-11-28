"""Generate/resume TalkPlay test predictions and score them against held-out labels."""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from .config import Settings
from .evaluation.metrics import prediction_key, summarize, validate_predictions
from .evaluation.protocol import CATALOG, DATASET, extract_cases, sample_sessions


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def write_json(path: Path, value):
    """Atomic write with retries: on Windows, a brief external lock (antivirus,
    OneDrive, an IDE file watcher) on a just-replaced small JSON file can make
    os.replace raise PermissionError even though nothing is wrong with the data.
    This file is rewritten on every single turn, so that window gets hit often
    enough in practice to abort an otherwise-healthy multi-hour run.
    """
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for attempt in range(5):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(0.2 * (attempt + 1))


def check_openrouter_allowance(settings, output, completed_turns, total_turns):
    from .evaluation.openrouter import require_turn_budget

    try:
        allowance = require_turn_budget(settings.api_key(), required=5)
    except RuntimeError as exc:
        write_json(
            output / "run_status.json",
            {
                "status": "stopped",
                "reason": str(exc),
                "completed_turns": completed_turns,
                "total_turns": total_turns,
            },
        )
        raise
    write_json(output / "allowance.json", allowance)


def local_fallback_response(settings, retriever, request, notices):
    from .agent import fallback_explanation
    from .ranking import rank_candidates
    from .schemas import Recommendation, RecommendationResponse

    results = [retriever.retrieve_text(request, request.message)]
    if request.user_id:
        results.extend(
            [retriever.retrieve_cf(request), retriever.retrieve_user_to_item(request)]
        )
    if request.reference_track_id:
        from .tools.item_to_item import make_item_to_item_tool

        collected = []
        tool = make_item_to_item_tool(retriever, request, collected)
        tool.invoke(
            {
                "track_id": request.reference_track_id,
                "vector_space": "metadata",
                "top_k": min(settings.candidate_count, 100),
            }
        )
        results.extend(collected)
    merged = retriever.merge_results(request, request.message, results)
    ranked = rank_candidates(merged, request, [])
    if not ranked:
        raise ValueError("Local fallback could not retrieve any catalog candidates.")
    return RecommendationResponse(
        kind="recommendations",
        message="Here are tracks that may fit your request.",
        recommendations=[
            Recommendation(
                track=item.candidate.track,
                score=item.score,
                explanation=fallback_explanation(item),
                supporting_users=item.candidate.supporting_users,
            )
            for item in ranked
        ],
        neighbors=merged.neighbors,
        notices=[
            *notices,
            "Used local retrieval, deterministic ranking, and template explanations.",
        ],
        mode="fallback",
    )


def read_checkpoint(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            rows.append(json.loads(line))
        except ValueError:
            raise ValueError(
                f"Invalid checkpoint JSON at {path.name}:{number}; repair before resuming."
            ) from None
    return rows


def append_checkpoint(path: Path, row):
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


SAFE_RECOVERY_PREFIXES = (
    "Agent explanation unavailable",
    "Agent did not finalize a ranking; used default ranking of retrieved candidates.",
)


def safe_deterministic_recovery(response) -> bool:
    """True when retrieval succeeded and only deterministic post-retrieval recovery ran."""
    return bool(response.recommendations) and bool(response.notices) and all(
        notice.startswith(SAFE_RECOVERY_PREFIXES) for notice in response.notices
    )


def load_inputs(settings, output, count, seed):
    """Snapshot public evaluation inputs once, pinning both dataset revisions."""
    path = output / "inputs.json"
    if path.exists():
        bundle = json.loads(path.read_text(encoding="utf-8"))
        if (bundle["sample_count"], bundle["seed"]) != (count, seed):
            raise ValueError(
                "This output directory uses a different sample. Choose another directory."
            )
        return bundle
    from datasets import load_dataset
    from huggingface_hub import HfApi

    api = HfApi()
    revision = api.dataset_info(DATASET).sha
    catalog_revision = api.dataset_info(CATALOG).sha
    rows = list(
        load_dataset(
            DATASET,
            split="test",
            revision=revision,
            streaming=True,
            cache_dir=str(settings.cache_dir / "datasets"),
        )
    )
    selected = sample_sessions(rows, count, seed)
    # Catalog denominator includes tracks lacking embeddings in our local index.
    catalog_ids = [
        str(row["track_id"])
        for row in load_dataset(
            CATALOG,
            split="all_tracks",
            revision=catalog_revision,
            streaming=True,
            cache_dir=str(settings.cache_dir / "datasets"),
        )
    ]
    if not catalog_ids or len(catalog_ids) != len(set(catalog_ids)):
        raise ValueError("Official catalog IDs are empty or duplicated.")
    # Strip hidden thoughts, goals and assessments even from the saved input snapshot.
    safe_rows = [
        {
            "session_id": row["session_id"],
            "user_id": row["user_id"],
            "user_profile": row.get("user_profile") or {},
            "conversations": [
                {key: entry[key] for key in ("role", "turn_number", "content")}
                for entry in row["conversations"]
            ],
        }
        for row in selected
    ]
    bundle = {
        "dataset": DATASET,
        "split": "test",
        "revision": revision,
        "catalog": CATALOG,
        "catalog_revision": catalog_revision,
        "total_test_sessions": len(rows),
        "sample_count": count,
        "seed": seed,
        "sessions": safe_rows,
        "catalog_ids": sorted(catalog_ids),
    }
    write_json(path, bundle)
    return bundle


def run(args):
    settings = Settings.from_env()
    turns_per_session = getattr(args, "turns_per_session", 8)
    fallback_provider = getattr(args, "fallback_provider", "none")
    allow_deterministic_recovery = getattr(args, "allow_deterministic_recovery", False)
    if not 1 <= turns_per_session <= 8:
        raise ValueError("Turn limit per session must be between 1 and 8.")
    settings.llm_provider = args.mode
    settings.explanation_provider = getattr(args, "explanation_provider", "same")
    settings.cf_history_mode = "official_test"
    settings.data_dir = (args.data_dir or settings.data_dir / "catalog").resolve()
    # ReAct decisions and explanations have separate caps. Both apply to Groq,
    # OpenRouter, and Ollama clients built from these settings.
    settings.max_output_tokens = getattr(args, "explanation_max_output_tokens", 2048)
    settings.react_max_output_tokens = getattr(args, "react_max_output_tokens", 512)
    settings.candidate_count = getattr(args, "candidate_count", 12)
    requested_call_delay = getattr(args, "provider_call_delay", None)
    settings.provider_call_delay = (
        0 if args.mode == "ollama" else 60
    ) if requested_call_delay is None else requested_call_delay
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    bundle = load_inputs(settings, output, args.sessions, args.seed)
    cases = [
        case
        for row in bundle["sessions"]
        for case in extract_cases(row)[:turns_per_session]
    ]
    catalog_ids = set(bundle["catalog_ids"])
    predictions_path = output / "checkpoint.jsonl"
    predictions = read_checkpoint(predictions_path)
    _, completed = validate_predictions(cases, predictions, catalog_ids)
    manifest_path = output / "manifest.json"
    existing_manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if not args.score_only:
        from .agent import build_agent, create_llm
        from .embeddings import LocalEmbedder
        from .retrieval import Retriever
        from .store import CatalogStore

        if not (settings.data_dir / "catalog.sqlite3").exists():
            raise ValueError("Full catalog is missing. Run music_recommender.ingest first.")
        store = CatalogStore(settings)
        if not store.state("ready") or (store.state("scope") or {}).get("sample") is not False:
            raise ValueError("Evaluation requires a ready full catalog, not a sample index.")
        from .cf_data import load_history

        prepared_dir = args.prepared_dir.resolve()
        history_report = load_history(store, prepared_dir, "official_test")
        if not store.state("cf_query_vectors_ready"):
            raise ValueError("Load published test query vectors with music_recommender.cf_data first.")
        source_root = Path(__file__).parent
        source_hash = digest(
            {
                str(p.relative_to(source_root)): p.read_text(encoding="utf-8")
                for p in sorted(source_root.rglob("*.py"))
            }
        )
        manifest = {
            "protocol": "public-test-teacher-forced-v1",
            "prepared_history": {
                "source": str(prepared_dir / "conversation_interactions.parquet"),
                "sha256": hashlib.sha256(
                    (prepared_dir / "conversation_interactions.parquet").read_bytes()
                ).hexdigest(),
                "eligible_rows": history_report,
                "query_vectors_hash": digest(store.records("cf_query_vectors")),
            },
            "input_hash": digest(bundle),
            "mode": args.mode,
            "turns_per_session": turns_per_session,
            "fallback_provider": fallback_provider if args.mode == "groq" else None,
            "fallback_model": (
                settings.openrouter_model
                if args.mode == "groq" and fallback_provider == "openrouter"
                else None
            ),
            "settings": settings.model_dump(mode="json"),
            "allow_fallbacks": args.allow_fallbacks,
            "allow_deterministic_recovery": allow_deterministic_recovery,
            "source_hash": source_hash,
            "catalog_identity": store.state("identity"),
            "catalog_counts": store.counts(),
            "catalog_scope": store.state("scope"),
        }
        if existing_manifest is not None and existing_manifest != manifest:
            raise ValueError(
                "Run configuration/code changed. Use a new output directory to avoid mixing results."
            )
        if predictions and existing_manifest is None:
            raise ValueError("Checkpoint has no manifest; cannot safely resume.")
        write_json(manifest_path, manifest)
        if not settings.api_key():
            raise ValueError(f"API key is required for --mode {args.mode}.")
        llm = create_llm(settings, settings.api_key())
        retriever = Retriever(settings, store, LocalEmbedder(settings))
        agent = build_agent(settings, retriever, llm)
        fallback_agent = None
        fallback_settings = settings.model_copy(update={"llm_provider": "openrouter"})
        groq_unavailable = False
        openrouter_unavailable = False
        indexed = set(store.records("tracks"))
        write_json(
            output / "coverage.json",
            {
                "official_catalog_size": len(catalog_ids),
                "indexed_catalog_size": len(indexed),
                "target_turns_missing_from_index": sum(
                    c.target_track_id not in indexed for c in cases
                ),
                "note": "Targets absent from the searchable index remain in evaluation and count as misses.",
            },
        )
        from tqdm.auto import tqdm

        pending_cases = (case for case in cases if case.key not in completed)
        progress = tqdm(
            pending_cases,
            total=len(cases),
            initial=len(completed),
            desc="Evaluating turns",
            unit="turn",
            dynamic_ncols=True,
        )
        for case in progress:
            progress.set_postfix(
                session=case.session_id,
                turn=case.turn_number,
                refresh=True,
            )
            if args.mode == "openrouter" and settings.openrouter_model.endswith(":free"):
                check_openrouter_allowance(
                    settings, output, len(predictions), len(cases)
                )
            started = time.monotonic()
            used_local_fallback = False
            if (
                args.mode == "groq"
                and args.allow_fallbacks
                and groq_unavailable
                and openrouter_unavailable
            ):
                response = local_fallback_response(
                    settings,
                    retriever,
                    case.request,
                    ["Groq and OpenRouter are unavailable for this run."],
                )
                used_local_fallback = True
            else:
                response = agent.invoke(
                    {"request": case.request, "notices": []}
                )["response"]
            if (
                response.mode == "fallback"
                and args.mode == "groq"
                and fallback_provider == "none"
            ):
                if args.allow_fallbacks:
                    response = local_fallback_response(
                        settings,
                        retriever,
                        case.request,
                        [*response.notices, "Provider fallback is disabled."],
                    )
                    used_local_fallback = True
                else:
                    reason = (
                        "Groq failed and provider fallback is disabled; "
                        "completed predictions remain checkpointed."
                    )
                    write_json(
                        output / "run_status.json",
                        {
                            "status": "stopped",
                            "reason": reason,
                            "completed_turns": len(predictions),
                            "total_turns": len(cases),
                        },
                    )
                    write_json(
                        output / "last_failure.json",
                        {
                            "session_id": case.session_id,
                            "turn_number": case.turn_number,
                            "notices": [*response.notices, reason],
                        },
                    )
                    raise RuntimeError(reason)
            if (
                response.mode == "fallback"
                and args.mode == "groq"
                and not used_local_fallback
            ):
                groq_notices = response.notices
                groq_unavailable = True

                def stop_or_use_local(reason, prior_notices, failed_case):
                    if args.allow_fallbacks:
                        return local_fallback_response(
                            settings,
                            retriever,
                            failed_case.request,
                            [*prior_notices, reason],
                        )
                    write_json(
                        output / "run_status.json",
                        {
                            "status": "stopped",
                            "reason": reason,
                            "completed_turns": len(predictions),
                            "total_turns": len(cases),
                        },
                    )
                    write_json(
                        output / "last_failure.json",
                        {
                            "session_id": failed_case.session_id,
                            "turn_number": failed_case.turn_number,
                            "notices": [*prior_notices, reason],
                        },
                    )
                    raise RuntimeError(reason)

                reason = None
                if not fallback_settings.openrouter_model.endswith(":free"):
                    reason = (
                        "Automatic OpenRouter fallback requires a configured :free model "
                        "to avoid unexpected charges."
                    )
                elif not fallback_settings.api_key():
                    reason = (
                        "OPENROUTER_API_KEY (or OPEN_ROUTER_API_KEY) is required "
                        "for automatic fallback."
                    )
                if reason:
                    response = stop_or_use_local(reason, groq_notices, case)
                    used_local_fallback = args.allow_fallbacks
                    openrouter_unavailable = True
                else:
                    try:
                        check_openrouter_allowance(
                            fallback_settings, output, len(predictions), len(cases)
                        )
                    except RuntimeError as exc:
                        openrouter_unavailable = True
                        response = stop_or_use_local(str(exc), groq_notices, case)
                        used_local_fallback = args.allow_fallbacks
                    else:
                        if fallback_agent is None:
                            fallback_llm = create_llm(
                                fallback_settings, fallback_settings.api_key()
                            )
                            fallback_agent = build_agent(
                                fallback_settings, retriever, fallback_llm
                            )
                        response = fallback_agent.invoke(
                            {"request": case.request, "notices": []}
                        )["response"]
                if not used_local_fallback and response.mode == "fallback":
                    openrouter_notices = response.notices
                    try:
                        check_openrouter_allowance(
                            fallback_settings, output, len(predictions), len(cases)
                        )
                    except RuntimeError as exc:
                        openrouter_unavailable = True
                        response = stop_or_use_local(
                            str(exc), [*groq_notices, *openrouter_notices], case
                        )
                        used_local_fallback = args.allow_fallbacks
                    if not used_local_fallback:
                        retry = fallback_agent.invoke(
                            {"request": case.request, "notices": []}
                        )["response"]
                        response = retry.model_copy(
                            update={
                                "notices": [
                                    "OpenRouter also fell back locally; retried this turn once.",
                                    *openrouter_notices,
                                    *retry.notices,
                                ]
                            }
                        )
                    if (
                        args.allow_fallbacks
                        and response.mode == "fallback"
                        and not response.recommendations
                    ):
                        response = local_fallback_response(
                            settings,
                            retriever,
                            case.request,
                            [*groq_notices, *response.notices],
                        )
                        used_local_fallback = True
                if not used_local_fallback:
                    response = response.model_copy(
                        update={
                            "notices": [
                                (
                                    "Groq failed; retried with "
                                    f"OpenRouter ({fallback_settings.openrouter_model})."
                                ),
                                *groq_notices,
                                *response.notices,
                            ]
                        }
                    )
            deterministic_recovery = safe_deterministic_recovery(response)
            if (
                response.mode == "fallback"
                and not args.allow_fallbacks
                and not (allow_deterministic_recovery and deterministic_recovery)
            ):
                write_json(
                    output / "run_status.json",
                    {
                        "status": "stopped",
                        "reason": "Provider or output validation failure; see last_failure.json.",
                        "completed_turns": len(predictions),
                        "total_turns": len(cases),
                    },
                )
                write_json(
                    output / "last_failure.json",
                    {
                        "session_id": case.session_id,
                        "turn_number": case.turn_number,
                        "notices": response.notices,
                    },
                )
                raise RuntimeError(
                    f"{args.mode} fell back locally. Run paused; inspect last_failure.json and rerun to resume."
                )
            row = {
                "session_id": case.session_id,
                "user_id": case.user_id,
                "turn_number": case.turn_number,
                "predicted_track_ids": [r.track.track_id for r in response.recommendations],
                "predicted_response": "\n".join(
                    f"{r.track.title} by {', '.join(r.track.artists)}: {r.explanation}"
                    for r in response.recommendations
                ),
                "mode": response.mode,
                "notices": response.notices,
                "deterministic_recovery": deterministic_recovery,
                "seconds": round(time.monotonic() - started, 3),
            }
            validate_predictions([case], [row], catalog_ids)
            append_checkpoint(predictions_path, row)
            predictions.append(row)
            write_json(
                output / "run_status.json",
                {
                    "status": "running",
                    "completed_turns": len(predictions),
                    "total_turns": len(cases),
                },
            )
            progress.set_postfix(
                mode=row["mode"],
                remaining=len(cases) - len(predictions),
                refresh=True,
            )
            if args.delay:
                time.sleep(args.delay)
    elif existing_manifest is None or existing_manifest["input_hash"] != digest(bundle):
        raise ValueError("Scoring requires the original manifest and matching input snapshot.")
    scores = summarize(cases, predictions, catalog_ids, seed=args.seed)
    write_json(
        output / "predictions.json",
        [
            {
                key: row[key]
                for key in (
                    "session_id",
                    "user_id",
                    "turn_number",
                    "predicted_track_ids",
                    "predicted_response",
                )
            }
            for row in predictions
        ],
    )
    all_sessions = len(bundle["sessions"]) == bundle["total_test_sessions"]
    scores["evaluation_scope"] = (
        "full_public_test"
        if all_sessions and turns_per_session == 8
        else "partial_session_public_test"
        if all_sessions
        else "sampled_public_test"
    )
    scores["turn_scope"] = f"First {turns_per_session} turns per sampled session."
    scores["protocol"] = (
        "Teacher-forced previous turns; no goals, specificity, thoughts or future answers."
    )
    scores["judge_note"] = (
        "Official Gemini judge is private. No judge score or full composite computed."
    )
    write_json(output / "scores.json", scores)
    if args.judge_model:
        from .evaluation.judge import JUDGE_PROMPT, judge_response

        key = os.getenv("OPENROUTER_API_KEY") or os.getenv("OPEN_ROUTER_API_KEY")
        if not key:
            raise ValueError("Metrics saved. Set OPEN_ROUTER_API_KEY for the Nemotron judge.")
        judge_manifest = {
            "provider": "openrouter",
            "model": args.judge_model,
            "prompt": JUDGE_PROMPT,
            "predictions_hash": digest(predictions),
            "inputs_hash": digest(bundle),
            "normalization": "(score - 1) / 4; equal dimension weights",
            "max_output_tokens": getattr(args, "judge_max_output_tokens", 512),
        }
        path = output / "judge_manifest.json"
        if path.exists() and json.loads(path.read_text()) != judge_manifest:
            raise ValueError("Judge configuration changed; use a separate run directory.")
        write_json(path, judge_manifest)
        judged = read_checkpoint(output / "judge_checkpoint.jsonl")
        judgments = {prediction_key(row): row["score"] for row in judged}
        if len(judgments) != len(judged) or not set(judgments) <= {case.key for case in cases}:
            raise ValueError("Judge checkpoint contains duplicate or unexpected turns.")
        by_key = {prediction_key(row): row for row in predictions}
        for case in cases:
            if case.key not in judgments:
                score = judge_response(
                    case.request,
                    by_key[case.key]["predicted_response"],
                    args.judge_model,
                    key,
                    max_tokens=getattr(args, "judge_max_output_tokens", 512),
                )
                judgments[case.key] = score.model_dump()
                append_checkpoint(
                    output / "judge_checkpoint.jsonl",
                    {
                        "session_id": case.session_id,
                        "turn_number": case.turn_number,
                        "score": score.model_dump(),
                    },
                )
                print(f"Judged {len(judgments)}/{len(cases)} turns (unofficial proxy).", flush=True)
        scores.update(summarize(cases, predictions, catalog_ids, judgments, seed=args.seed))
        scores["judge_note"] = (
            "Unofficial OpenRouter judge with a public local prompt; not the official Gemini blind-set score."
        )
        write_json(output / "scores.json", scores)
    print(json.dumps(scores, indent=2), flush=True)
    write_json(
        output / "run_status.json",
        {
            "status": "complete",
            "completed_turns": len(predictions),
            "total_turns": len(cases),
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sessions", type=int, default=100, help="Random complete sessions; 0 means all."
    )
    parser.add_argument(
        "--turns-per-session",
        type=int,
        default=8,
        help="Evaluate only the first 1-8 turns per sampled session.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", choices=["groq", "openrouter", "ollama"], default="groq")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument(
        "--prepared-dir", type=Path,
        default=Path(__file__).resolve().parents[3] / "prepared-dataset-eda" / "data",
        help="Prepared dataset directory; only positive labeled training interactions are used.",
    )
    parser.add_argument("--explanation-provider", choices=["same", "openrouter"], default="same")
    parser.add_argument(
        "--fallback-provider",
        choices=["none", "openrouter"],
        default="none",
        help="Optional provider fallback after Groq failure (default: none).",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--react-max-output-tokens", type=int, default=512,
        help="Output-token cap per ReAct tool-selection call (default: 512).",
    )
    parser.add_argument(
        "--explanation-max-output-tokens", type=int, default=2048,
        help="Output-token cap per explanation call (default: 2048).",
    )
    parser.add_argument(
        "--judge-max-output-tokens", type=int, default=512,
        help="Output-token cap per optional judge call (default: 512).",
    )
    parser.add_argument(
        "--provider-call-delay",
        type=float,
        default=None,
        help="Minimum seconds between provider calls (default: 60 remote, 0 Ollama).",
    )
    parser.add_argument(
        "--candidate-count", type=int, default=12,
        help="Per-tool candidate volume; lower than the interactive default of 24 "
        "because evaluation turns routinely chain several retrieval tools in one turn.",
    )
    parser.add_argument(
        "--delay", type=float, default=0, help="Seconds between recommendation turns."
    )
    parser.add_argument(
        "--allow-fallbacks",
        action="store_true",
        help="Permit explicitly labeled mixed-mode results.",
    )
    parser.add_argument(
        "--allow-deterministic-recovery",
        action="store_true",
        help=(
            "Permit deterministic ranking of retrieved candidates and catalog-grounded template "
            "explanations; retrieval/provider fallbacks still stop the run."
        ),
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Score saved predictions without regenerating them.",
    )
    parser.add_argument(
        "--judge-model",
        default=Settings.from_env().openrouter_model,
        help="OpenRouter judge model; defaults to configured Nemotron.",
    )
    parser.add_argument(
        "--no-judge",
        dest="judge_model",
        action="store_const",
        const=None,
        help="Compute retrieval/diversity metrics only.",
    )
    args = parser.parse_args()
    if args.sessions < 0 or args.delay < 0 or (
        args.provider_call_delay is not None and args.provider_call_delay < 0
    ):
        parser.error("Sessions and delays must be nonnegative.")
    if not 1 <= args.turns_per_session <= 8:
        parser.error("Turns per session must be between 1 and 8.")
    if args.react_max_output_tokens < 256:
        parser.error("ReAct output allowance must be at least 256 tokens.")
    if args.explanation_max_output_tokens < 512:
        parser.error("Explanation output allowance must be at least 512 tokens.")
    if args.judge_max_output_tokens < 128:
        parser.error("Judge output allowance must be at least 128 tokens.")
    if args.candidate_count < 1:
        parser.error("Candidate count must be at least 1.")
    try:
        run(args)
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"Evaluation stopped: {exc}\n")


if __name__ == "__main__":
    main()
