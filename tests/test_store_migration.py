"""Milestone 1b: backward-compatible JSON schema migration for the local store.

A record written before co-teaching support must still load, must keep its active
schedule byte-for-byte, and must have its pending proposals invalidated safely rather
than failing later as an opaque fingerprint error.
"""

import json
from pathlib import Path

from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    Assignment,
    DayOfWeek,
    OperationType,
    ProposalStatus,
    ResourceType,
    ScheduleProposal,
    compute_schedule_state_fingerprint,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.repository.local_json import (
    CURRENT_SCHEMA_VERSION,
    LEGACY_SCHEMA_VERSION,
)


def _write_legacy_store(store_path: Path, *, with_pending: bool = False) -> dict:
    """Write a store file in the pre-co-teaching shape: no schema_version, no co_person_ids."""
    repo = LocalJsonRepository(store_path)
    repo.initialize_if_empty(build_cs_department_seed())

    if with_pending:
        active = repo.get_active_schedule()
        candidate = active.model_copy(deep=True)
        candidate.activities.append(
            candidate.activities[0].model_copy(
                update={"id": "act_legacy_pending", "title": "Legacy Pending Class"}
            )
        )
        candidate.assignments.append(
            Assignment(
                activity_id="act_legacy_pending",
                day=DayOfWeek.WED,
                start_slot=16,
                end_slot=18,
                resource_id="room_lh_101",
            )
        )
        repo.save_proposal(
            ScheduleProposal(
                proposal_id="prop_legacy",
                base_revision=active.revision_number,
                operation=OperationType.ADD,
                summary="Legacy pending proposal written before migration.",
                proposed_state=candidate,
                solver_status="OPTIMAL",
                validation_passed=True,
                validated_state_hash=compute_schedule_state_fingerprint(candidate),
                status=ProposalStatus.PENDING,
            )
        )

    raw = json.loads(store_path.read_text(encoding="utf-8"))
    # Strip everything the v2 schema added, reproducing a genuine legacy record.
    raw.pop("schema_version", None)
    for activity in raw["active_schedule"]["activities"]:
        activity.pop("co_person_ids", None)
    for proposal in raw.get("proposals", {}).values():
        proposal.pop("catalog_additions", None)
        for activity in proposal.get("proposed_state", {}).get("activities", []):
            activity.pop("co_person_ids", None)
    store_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return raw


def test_legacy_record_is_detected_from_raw_json(tmp_path: Path) -> None:
    """Raw version detection must not be fooled by Pydantic filling new defaults."""
    store_path = tmp_path / "schedule_store.json"
    _write_legacy_store(store_path)
    repo = LocalJsonRepository(store_path)

    assert repo.read_raw_schema_version() == LEGACY_SCHEMA_VERSION
    assert "schema_version" not in json.loads(store_path.read_text(encoding="utf-8"))


def test_legacy_record_loads_with_empty_co_person_ids(tmp_path: Path) -> None:
    """Old activities load cleanly and gain an empty co-instructor list."""
    store_path = tmp_path / "schedule_store.json"
    _write_legacy_store(store_path)
    repo = LocalJsonRepository(store_path)

    active = repo.get_active_schedule()
    assert len(active.activities) == 10
    for activity in active.activities:
        assert activity.co_person_ids == []


def test_reading_a_legacy_store_does_not_rewrite_it(tmp_path: Path) -> None:
    """The read path is side-effect free: it must never advance the stored version."""
    store_path = tmp_path / "schedule_store.json"
    _write_legacy_store(store_path)
    repo = LocalJsonRepository(store_path)
    before_bytes = store_path.read_bytes()

    repo.get_active_schedule()
    repo.list_history()
    assert repo.read_raw_schema_version() == LEGACY_SCHEMA_VERSION

    assert store_path.read_bytes() == before_bytes


def test_migration_preserves_active_schedule_and_appends_one_audit_entry(tmp_path: Path) -> None:
    """Migration upgrades the schema without touching schedule data."""
    store_path = tmp_path / "schedule_store.json"
    _write_legacy_store(store_path)
    repo = LocalJsonRepository(store_path)

    before = repo.get_active_schedule()
    history_before = repo.list_history()

    invalidated = repo.migrate_if_needed()

    assert invalidated == 0
    assert repo.read_raw_schema_version() == CURRENT_SCHEMA_VERSION

    after = repo.get_active_schedule()
    assert after.revision_number == before.revision_number
    assert [a.model_dump() for a in after.activities] == [
        a.model_dump() for a in before.activities
    ]
    assert [a.model_dump() for a in after.assignments] == [
        a.model_dump() for a in before.assignments
    ]
    assert [p.model_dump() for p in after.people] == [p.model_dump() for p in before.people]

    history_after = repo.list_history()
    assert len(history_after) == len(history_before) + 1
    migration_entry = history_after[-1]
    assert migration_entry.operation == "MIGRATE"
    assert migration_entry.actor == "system"
    assert "schema v1" in migration_entry.summary


def test_migration_invalidates_pre_migration_pending_proposals(tmp_path: Path) -> None:
    """A pending proposal fingerprinted under the old schema is failed closed as STALE."""
    store_path = tmp_path / "schedule_store.json"
    _write_legacy_store(store_path, with_pending=True)
    repo = LocalJsonRepository(store_path)

    assert repo.get_proposal("prop_legacy").status == ProposalStatus.PENDING

    invalidated = repo.migrate_if_needed()

    assert invalidated == 1
    assert repo.get_proposal("prop_legacy").status == ProposalStatus.STALE
    assert "1 pre-migration pending proposal(s) invalidated" in repo.list_history()[-1].summary


def test_migration_is_idempotent(tmp_path: Path) -> None:
    """A second migration is a no-op and appends no further audit entries."""
    store_path = tmp_path / "schedule_store.json"
    _write_legacy_store(store_path)
    repo = LocalJsonRepository(store_path)

    # First run upgrades the record; this store has no pending proposals to invalidate.
    assert repo.migrate_if_needed() == 0
    assert repo.read_raw_schema_version() == CURRENT_SCHEMA_VERSION
    history_after_first = repo.list_history()
    assert history_after_first[-1].operation == "MIGRATE"
    bytes_after_first = store_path.read_bytes()

    assert repo.migrate_if_needed() == 0
    assert repo.migrate_if_needed() == 0
    assert repo.list_history() == history_after_first
    assert store_path.read_bytes() == bytes_after_first


def test_initialize_if_empty_migrates_an_existing_legacy_store(tmp_path: Path) -> None:
    """Startup migrates once, so the UI never meets an un-upgraded record."""
    store_path = tmp_path / "schedule_store.json"
    _write_legacy_store(store_path, with_pending=True)

    repo = LocalJsonRepository(store_path)
    active = repo.initialize_if_empty(build_cs_department_seed())

    assert repo.read_raw_schema_version() == CURRENT_SCHEMA_VERSION
    assert active.revision_number == 1
    assert len(active.activities) == 10
    assert repo.get_proposal("prop_legacy").status == ProposalStatus.STALE


def test_fresh_store_is_written_at_the_current_schema_version(tmp_path: Path) -> None:
    """A newly created store must not look like a legacy record on the next startup."""
    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    repo.initialize_if_empty(build_cs_department_seed())

    assert repo.read_raw_schema_version() == CURRENT_SCHEMA_VERSION
    assert repo.migrate_if_needed() == 0


def test_reset_to_seed_keeps_history_and_current_schema_version(tmp_path: Path) -> None:
    """Resets stay append-only and keep the store at the current schema version."""
    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    repo.initialize_if_empty(build_cs_department_seed())
    history_before = repo.list_history()

    repo.reset_to_seed(build_cs_department_seed(), actor="judge")

    history_after = repo.list_history()
    assert len(history_after) == len(history_before) + 1
    assert history_after[: len(history_before)] == history_before
    assert history_after[-1].operation == "RESET"
    assert repo.read_raw_schema_version() == CURRENT_SCHEMA_VERSION


def test_reset_to_unscheduled_catalog_keeps_history(tmp_path: Path) -> None:
    """Clearing placements must not erase the audit trail either."""
    store_path = tmp_path / "schedule_store.json"
    repo = LocalJsonRepository(store_path)
    repo.initialize_if_empty(build_cs_department_seed())
    history_before = repo.list_history()

    cleared = repo.reset_to_unscheduled_catalog(actor="judge")

    assert cleared.assignments == []
    assert len(cleared.activities) == 10
    history_after = repo.list_history()
    assert len(history_after) == len(history_before) + 1
    assert history_after[: len(history_before)] == history_before
    assert "Cleared all 10 activity assignment(s)" in history_after[-1].summary


def test_unparseable_store_reports_legacy_version_rather_than_crashing(tmp_path: Path) -> None:
    """Raw detection degrades safely on a corrupt file instead of raising."""
    store_path = tmp_path / "schedule_store.json"
    store_path.write_text("{not valid json", encoding="utf-8")
    repo = LocalJsonRepository(store_path)

    assert repo.read_raw_schema_version() == LEGACY_SCHEMA_VERSION


def test_absent_store_needs_no_migration(tmp_path: Path) -> None:
    """Nothing stored means nothing to migrate."""
    repo = LocalJsonRepository(tmp_path / "missing.json")
    assert repo.read_raw_schema_version() == CURRENT_SCHEMA_VERSION
    assert repo.migrate_if_needed() == 0
