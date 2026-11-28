"""Explicitly invoked CLI verification and optional live Gemini acceptance runner."""

import argparse
import json
from pathlib import Path
import tempfile

from zeroclash.agent.client import check_client_readiness, run_connectivity_smoke_test
from zeroclash.agent.runtime import ZeroClashAgentRuntime
from zeroclash.agent.session import AgentSessionState
from zeroclash.config import AgentExecutionMode, Settings
from zeroclash.data import build_cs_department_seed
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService

LIVE_ACCEPTANCE_PROMPTS: tuple[str, ...] = (
    # NOTE: the seed data already has a "Database Systems" lecture for BSCS-4A
    # (act_bscs4a_db). Naming this new activity "Database Systems" for the same
    # group would be a genuinely ambiguous duplicate-course ADD request (the agent
    # should ask for clarification rather than guess), so this prompt uses a
    # distinct title to exercise the ADD + explicit hard "on Tuesday" requirement
    # end-to-end instead.
    "Add a Database Systems Lab session for BSCS-4A on Tuesday, and don't move other classes.",
    "Sir Bilal Wednesday ko available nahi hain. Unki affected classes reschedule kar dein, lekin doosri classes ko move na karein.",
)


def run_live_acceptance_prompts(
    settings: Settings | None = None,
    *,
    execution_mode: AgentExecutionMode | None = None,
) -> int:
    """Execute the two optional live Gemini acceptance prompts against an isolated temporary store."""
    cfg = settings or Settings()
    effective_mode: AgentExecutionMode = (
        execution_mode if execution_mode is not None else cfg.agent_execution_mode
    )
    readiness = check_client_readiness(cfg)
    if not readiness.ready:
        print("Readiness check failed:", "; ".join(readiness.errors))
        return 1

    session = AgentSessionState(max_api_calls=cfg.max_gemini_calls_per_session)
    smoke = run_connectivity_smoke_test(cfg, session=session)
    print("Connectivity smoke test:", smoke.model_dump_json(indent=2))
    if not smoke.ok:
        return 1

    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, prompt in enumerate(LIVE_ACCEPTANCE_PROMPTS, start=1):
            store_path = Path(tmp_dir) / f"prompt_{idx}" / "schedule_store.json"
            repo = LocalJsonRepository(store_path)
            baseline = repo.initialize_if_empty(build_cs_department_seed())
            service = SchedulerService(repository=repo)
            runtime = ZeroClashAgentRuntime(
                scheduler_service=service,
                settings=cfg,
                execution_mode=effective_mode,
            )

            result = runtime.run_turn(prompt, session=session)
            active_after = repo.get_active_schedule()
            report = {
                "prompt_number": idx,
                "prompt": prompt,
                "execution_mode": result.execution_mode,
                "status": result.status,
                "assistant_message": result.assistant_message,
                "tools_requested": result.trace.tools_requested,
                "tool_calls": [tc.model_dump(mode="json") for tc in result.trace.tool_calls],
                "solver_statuses": result.trace.solver_statuses,
                "validation_outcomes": result.trace.validation_outcomes,
                "latest_proposal_id": result.latest_proposal_id,
                "committed_proposal_ids": result.committed_proposal_ids,
                "committed_revisions": result.committed_revisions,
                "requires_human_approval": result.requires_human_approval,
                "partial_completion": result.partial_completion,
                "active_revision_after": active_after.revision_number,
                "active_revision_unchanged": active_after.revision_number == baseline.revision_number,
                "active_schedule_uncommitted": active_after == baseline,
                "session_api_calls_used": session.api_calls_used,
            }
            print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    """CLI entry point for non-automatic readiness, smoke, and live acceptance verification."""
    parser = argparse.ArgumentParser(description="ZeroClash Gemini agent verification CLI")
    parser.add_argument(
        "--check-readiness",
        action="store_true",
        help="Run zero-cost local readiness checks without making any Gemini API calls.",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run explicit live Gemini Developer API connectivity and model smoke test.",
    )
    parser.add_argument(
        "--acceptance",
        action="store_true",
        help="Run optional live English + Roman Urdu Gemini acceptance prompts on isolated synthetic data.",
    )
    parser.add_argument(
        "--mode",
        choices=["autonomous", "approval"],
        default=None,
        help="Execution mode override for --acceptance (defaults to configured agent_execution_mode).",
    )
    args = parser.parse_args()

    cfg = Settings()
    if args.check_readiness:
        report = check_client_readiness(cfg)
        print(report.model_dump_json(indent=2))
        return 0 if report.ready else 1

    if args.verify:
        smoke = run_connectivity_smoke_test(cfg)
        print(smoke.model_dump_json(indent=2))
        return 0 if smoke.ok else 1

    if args.acceptance:
        return run_live_acceptance_prompts(cfg, execution_mode=args.mode)

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
