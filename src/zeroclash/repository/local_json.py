"""Local JSON file repository supporting development without Google Cloud credentials."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
import threading

from pydantic import BaseModel, Field

from zeroclash.domain.exceptions import (
    EntityNotFoundError,
    ScheduleValidationError,
    StaleProposalError,
)
from zeroclash.domain.models import (
    ChangeHistoryEntry,
    OperationType,
    ProposalStatus,
    ScheduleProposal,
    ScheduleState,
    compute_catalog_additions_fingerprint,
    compute_generation_context_fingerprint,
    compute_repair_context_fingerprint,
    compute_schedule_state_fingerprint,
    verify_sha256_fingerprint,
)
from zeroclash.repository.base import ScheduleRepository


# Schema history:
#   1 - original: activities had a single `person_id`.
#   2 - adds `Activity.co_person_ids` (co-teaching) and proposal `catalog_additions`.
# Stored-record schema history:
#   v1 - original records, before co-teaching
#   v2 - adds Activity.co_person_ids and ScheduleProposal.catalog_additions
#   v3 - adds ScheduleState.profile (InstitutionProfile), ScheduleState.subject_requirements,
#        Group academic metadata, and Activity.subject_requirement_id
#   v4 - adds SubjectRequirement.allow_automatic_substitution and Person.max_weekly_slots
CURRENT_SCHEMA_VERSION = 4
LEGACY_SCHEMA_VERSION = 1

SCHEMA_VERSION_DESCRIPTIONS: dict[int, str] = {
    2: "co-instructor support",
    3: "institution profile and subject requirements",
    4: "substitution permission and weekly workload limits",
}


class _LocalStoreDocument(BaseModel):
    """On-disk JSON structure storing active schedule, proposals, and change history.

    `schema_version` is absent from records written before co-teaching support, so it
    defaults to the legacy version; SCHEMA_VERSION_DESCRIPTIONS records what each later
    version added. Nothing in the read path ever rewrites it: only
    `migrate_if_needed()` advances a stored record, and only after it has detected the
    original version from the raw JSON.
    """

    schema_version: int = Field(default=LEGACY_SCHEMA_VERSION, ge=1)
    active_schedule: ScheduleState
    proposals: dict[str, ScheduleProposal] = Field(default_factory=dict)
    history: list[ChangeHistoryEntry] = Field(default_factory=list)


class LocalJsonRepository(ScheduleRepository):
    """Thread-safe local JSON persistence implementing ScheduleRepository."""

    def __init__(self, file_path: Path | str) -> None:
        self.file_path = Path(file_path)
        self._lock = threading.RLock()

    def _has_stored_document(self) -> bool:
        """Return True when a non-empty store file exists on disk."""
        return self.file_path.exists() and bool(
            self.file_path.read_text(encoding="utf-8").strip()
        )

    def read_raw_schema_version(self) -> int:
        """Detect the stored schema version from the RAW JSON, without model validation.

        This is deliberately independent of `_read_store()`: Pydantic normalization fills
        new fields with their defaults (an old activity gains an empty `co_person_ids`),
        which would otherwise make a legacy record indistinguishable from a current one.
        A record with no `schema_version` key is a legacy record. An absent or empty file
        has nothing to migrate and reports the current version.
        """
        if not self._has_stored_document():
            return CURRENT_SCHEMA_VERSION
        try:
            raw_document = json.loads(self.file_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return LEGACY_SCHEMA_VERSION
        if not isinstance(raw_document, dict):
            return LEGACY_SCHEMA_VERSION
        raw_version = raw_document.get("schema_version", LEGACY_SCHEMA_VERSION)
        if isinstance(raw_version, bool) or not isinstance(raw_version, int):
            return LEGACY_SCHEMA_VERSION
        return raw_version if raw_version >= 1 else LEGACY_SCHEMA_VERSION

    def _read_store(self) -> _LocalStoreDocument:
        """Load and validate the JSON store from disk.

        Read-only: a legacy record is normalized in memory (old activities gain an empty
        `co_person_ids`) but its stored `schema_version` is never advanced here.
        """
        if not self.file_path.exists():
            raise EntityNotFoundError("schedule_store", str(self.file_path))
        raw_text = self.file_path.read_text(encoding="utf-8")
        if not raw_text.strip():
            raise EntityNotFoundError("schedule_store", str(self.file_path))
        return _LocalStoreDocument.model_validate_json(raw_text)

    def migrate_if_needed(self) -> int:
        """Upgrade a legacy stored record to the current schema, idempotently.

        Active schedule data is left exactly as it was. Any PENDING proposal is marked
        STALE, because its `validated_state_hash` was computed over the pre-migration
        canonical JSON and can no longer match: failing closed with a recorded reason is
        safer and clearer than letting it fail later as an opaque integrity error. Exactly
        one MIGRATE audit entry is appended, and the upgraded document is written
        atomically. Returns the number of pending proposals invalidated.
        """
        with self._lock:
            stored_version = self.read_raw_schema_version()
            if stored_version >= CURRENT_SCHEMA_VERSION:
                return 0

            document = self._read_store()
            now = datetime.now(timezone.utc)
            invalidated = 0
            for proposal_id, proposal in list(document.proposals.items()):
                if proposal.status == ProposalStatus.PENDING:
                    document.proposals[proposal_id] = proposal.model_copy(
                        update={"status": ProposalStatus.STALE, "resolved_at": now}
                    )
                    invalidated += 1

            document.schema_version = CURRENT_SCHEMA_VERSION
            document.history.append(
                ChangeHistoryEntry(
                    revision_number=document.active_schedule.revision_number,
                    timestamp=now,
                    operation="MIGRATE",
                    actor="system",
                    summary=(
                        f"Migrated local schedule store from schema v{stored_version} to "
                        f"v{CURRENT_SCHEMA_VERSION} ("
                        + ", ".join(
                            SCHEMA_VERSION_DESCRIPTIONS[version]
                            for version in sorted(SCHEMA_VERSION_DESCRIPTIONS)
                            if stored_version < version <= CURRENT_SCHEMA_VERSION
                        )
                        + f"). Active schedule data unchanged; {invalidated} "
                        "pre-migration pending proposal(s) invalidated because their "
                        "integrity fingerprints predate the schema change."
                    ),
                    moved_activity_ids=[],
                )
            )
            self._write_store_atomic(document)
            return invalidated

    def _write_store_atomic(self, document: _LocalStoreDocument) -> None:
        """Write JSON safely via a same-directory temporary file and atomic replace."""
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        payload = document.model_dump_json(indent=2)
        fd, tmp_name = tempfile.mkstemp(
            dir=str(self.file_path.parent),
            prefix=f".{self.file_path.stem}_",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.file_path)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)
            raise

    def initialize_if_empty(self, seed_state: ScheduleState) -> ScheduleState:
        """Initialize the local JSON store from seed_state only if missing or empty.

        An existing store is migrated to the current schema first, so a record written
        before co-teaching support is upgraded exactly once, at startup, rather than
        failing later with an opaque fingerprint error.
        """
        with self._lock:
            if self._has_stored_document():
                self.migrate_if_needed()
                return self._read_store().active_schedule.model_copy(deep=True)

            initial_state = seed_state.model_copy(
                deep=True,
                update={"revision_number": 1, "updated_at": datetime.now(timezone.utc)},
            )
            doc = _LocalStoreDocument(
                schema_version=CURRENT_SCHEMA_VERSION,
                active_schedule=initial_state,
                proposals={},
                history=[
                    ChangeHistoryEntry(
                        revision_number=1,
                        timestamp=initial_state.updated_at,
                        operation="SEED",
                        actor="system",
                        summary="Initialized baseline schedule.",
                        moved_activity_ids=[],
                    )
                ],
            )
            self._write_store_atomic(doc)
            return initial_state.model_copy(deep=True)

    def backup_store(self) -> Path | None:
        """Copy the current store beside itself with a UTC timestamp, returning the path.

        Returns None when there is nothing stored yet. This is the safety net for a
        destructive workspace replacement: the previous institution's catalog, timetable,
        proposals, and full audit history remain recoverable as a plain JSON file.
        """
        with self._lock:
            return self._backup_store_unlocked()

    def _backup_store_unlocked(self) -> Path | None:
        """Write the timestamped backup copy. The caller must already hold the lock."""
        if not self._has_stored_document():
            return None
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = self.file_path.with_name(
            f"{self.file_path.stem}.backup-{stamp}{self.file_path.suffix}"
        )
        counter = 2
        while backup_path.exists():
            backup_path = self.file_path.with_name(
                f"{self.file_path.stem}.backup-{stamp}-{counter}{self.file_path.suffix}"
            )
            counter += 1
        backup_path.write_bytes(self.file_path.read_bytes())
        return backup_path

    def describe_existing_workspace(self) -> dict[str, object] | None:
        """Summarize what a workspace replacement would overwrite, or None if empty.

        Read-only. The service calls this BEFORE asking for replacement confirmation, so
        the warning an administrator sees names the real institution and real counts.
        """
        with self._lock:
            if not self._has_stored_document():
                return None
            state = self._read_store().active_schedule
            return {
                "institution_name": state.profile.name,
                "institution_type": state.profile.institution_type.value,
                "revision_number": state.revision_number,
                "people": len(state.people),
                "groups": len(state.groups),
                "resources": len(state.resources),
                "subject_requirements": len(state.subject_requirements),
                "activities": len(state.activities),
                "assignments": len(state.assignments),
            }

    def initialize_workspace(
        self,
        workspace_state: ScheduleState,
        actor: str = "human",
        summary: str = "Created a new institution workspace.",
    ) -> tuple[ScheduleState, Path | None]:
        """Replace the active schedule with a new institution workspace at revision 1.

        The previous record is backed up first, the change history stays append-only, and
        every pending proposal is marked STALE because it was fingerprinted against an
        institution that no longer exists. Overwrite AUTHORIZATION is the service's job:
        by the time this is called the caller has already confirmed the replacement.

        Returns the committed state and the path the previous record was backed up to
        (None when there was nothing to back up).
        """
        with self._lock:
            now = datetime.now(timezone.utc)
            existing_proposals: dict[str, ScheduleProposal] = {}
            existing_history: list[ChangeHistoryEntry] = []
            backup_path: Path | None = None
            if self._has_stored_document():
                backup_path = self._backup_store_unlocked()
                existing_doc = self._read_store()
                existing_history = list(existing_doc.history)
                for prop_id, prop in existing_doc.proposals.items():
                    if prop.status == ProposalStatus.PENDING:
                        existing_proposals[prop_id] = prop.model_copy(
                            update={"status": ProposalStatus.STALE, "resolved_at": now}
                        )
                    else:
                        existing_proposals[prop_id] = prop

            new_state = workspace_state.model_copy(
                deep=True,
                update={"revision_number": 1, "updated_at": now},
            )
            doc = _LocalStoreDocument(
                schema_version=CURRENT_SCHEMA_VERSION,
                active_schedule=new_state,
                proposals=existing_proposals,
                history=[
                    *existing_history,
                    ChangeHistoryEntry(
                        revision_number=1,
                        timestamp=now,
                        operation="WORKSPACE",
                        actor=actor,
                        summary=summary,
                        moved_activity_ids=[],
                    ),
                ],
            )
            self._write_store_atomic(doc)
            return new_state, backup_path

    def set_automatic_substitution(
        self,
        permitted_requirement_ids: set[str],
        actor: str = "human",
    ) -> ScheduleState:
        """Record which subjects permit automatic substitution, as a new audited revision.

        Only the permission flags change. Pending proposals become STALE because they
        were prepared under the previous permissions.
        """
        with self._lock:
            document = self._read_store()
            active = document.active_schedule
            now = datetime.now(timezone.utc)
            requirements = [
                requirement.model_copy(
                    update={
                        "allow_automatic_substitution": requirement.id
                        in permitted_requirement_ids
                    }
                )
                for requirement in active.subject_requirements
            ]
            next_state = active.model_copy(
                deep=True,
                update={
                    "revision_number": active.revision_number + 1,
                    "subject_requirements": requirements,
                    "updated_at": now,
                },
            )
            for proposal_id, proposal in list(document.proposals.items()):
                if proposal.status == ProposalStatus.PENDING:
                    document.proposals[proposal_id] = proposal.model_copy(
                        update={"status": ProposalStatus.STALE, "resolved_at": now}
                    )
            permitted = sorted(
                f"{r.subject} ({r.id})"
                for r in requirements
                if r.allow_automatic_substitution
            )
            document.active_schedule = next_state
            document.history.append(
                ChangeHistoryEntry(
                    revision_number=next_state.revision_number,
                    timestamp=now,
                    operation="WORKSPACE",
                    actor=actor,
                    summary=(
                        "Automatic substitution permission now granted for: "
                        + (", ".join(permitted) if permitted else "no subjects")
                        + "."
                    ),
                    moved_activity_ids=[],
                )
            )
            self._write_store_atomic(document)
            return next_state

    def reset_to_seed(
        self,
        seed_state: ScheduleState,
        actor: str = "human",
    ) -> ScheduleState:
        """Reset active schedule to revision 1, mark pending proposals stale, and record reset.

        The change history is append-only: resetting the schedule records a RESET entry
        and never destroys the audit trail that preceded it.
        """
        with self._lock:
            now = datetime.now(timezone.utc)
            existing_proposals: dict[str, ScheduleProposal] = {}
            existing_history: list[ChangeHistoryEntry] = []
            if self._has_stored_document():
                existing_doc = self._read_store()
                # Loading the demo over a different institution must stay recoverable.
                active = existing_doc.active_schedule
                if active.subject_requirements or active.profile != seed_state.profile:
                    self._backup_store_unlocked()
                existing_history = list(existing_doc.history)
                for prop_id, prop in existing_doc.proposals.items():
                    if prop.status == ProposalStatus.PENDING:
                        existing_proposals[prop_id] = prop.model_copy(
                            update={"status": ProposalStatus.STALE, "resolved_at": now}
                        )
                    else:
                        existing_proposals[prop_id] = prop

            reset_state = seed_state.model_copy(
                deep=True,
                update={"revision_number": 1, "updated_at": now},
            )
            doc = _LocalStoreDocument(
                schema_version=CURRENT_SCHEMA_VERSION,
                active_schedule=reset_state,
                proposals=existing_proposals,
                history=[
                    *existing_history,
                    ChangeHistoryEntry(
                        revision_number=1,
                        timestamp=now,
                        operation="RESET",
                        actor=actor,
                        summary="Reset schedule to baseline demonstration seed.",
                        moved_activity_ids=[],
                    ),
                ],
            )
            self._write_store_atomic(doc)
            return reset_state.model_copy(deep=True)

    def reset_to_unscheduled_catalog(self, actor: str = "human") -> ScheduleState:
        """Clear all assignments at revision 1 while preserving the full academic catalog."""
        with self._lock:
            now = datetime.now(timezone.utc)
            doc = self._read_store()

            for prop_id, prop in list(doc.proposals.items()):
                if prop.status == ProposalStatus.PENDING:
                    doc.proposals[prop_id] = prop.model_copy(
                        update={"status": ProposalStatus.STALE, "resolved_at": now}
                    )

            unscheduled_state = doc.active_schedule.model_copy(
                deep=True,
                update={
                    "assignments": [],
                    "revision_number": 1,
                    "updated_at": now,
                },
            )
            doc.active_schedule = unscheduled_state
            # Append-only audit trail: clearing placements must not erase history.
            doc.history.append(
                ChangeHistoryEntry(
                    revision_number=1,
                    timestamp=now,
                    operation="RESET",
                    actor=actor,
                    summary=(
                        f"Cleared all {len(unscheduled_state.activities)} activity assignment(s) "
                        "while preserving the academic catalog for complete timetable generation."
                    ),
                    moved_activity_ids=[],
                )
            )
            self._write_store_atomic(doc)
            return unscheduled_state.model_copy(deep=True)

    def get_active_schedule(self) -> ScheduleState:
        """Return the currently committed ScheduleState."""
        with self._lock:
            return self._read_store().active_schedule.model_copy(deep=True)

    def save_proposal(self, proposal: ScheduleProposal) -> ScheduleProposal:
        """Store a proposal in the local JSON repository."""
        with self._lock:
            doc = self._read_store()
            stored = proposal.model_copy(deep=True)
            doc.proposals[stored.proposal_id] = stored
            self._write_store_atomic(doc)
            return stored.model_copy(deep=True)

    def get_proposal(self, proposal_id: str) -> ScheduleProposal:
        """Return a proposal by ID or raise EntityNotFoundError."""
        with self._lock:
            doc = self._read_store()
            proposal = doc.proposals.get(proposal_id)
            if proposal is None:
                raise EntityNotFoundError("proposal", proposal_id)
            return proposal.model_copy(deep=True)

    def commit_proposal(
        self,
        proposal_id: str,
        actor: str = "human",
    ) -> ScheduleState:
        """Commit a validated pending proposal if active revision matches base_revision."""
        with self._lock:
            doc = self._read_store()
            proposal = doc.proposals.get(proposal_id)
            if proposal is None:
                raise EntityNotFoundError("proposal", proposal_id)

            active_revision = doc.active_schedule.revision_number
            now = datetime.now(timezone.utc)

            if proposal.status == ProposalStatus.STALE:
                raise StaleProposalError(
                    proposal_id=proposal_id,
                    expected_revision=proposal.base_revision,
                    actual_revision=active_revision,
                )

            if proposal.status != ProposalStatus.PENDING:
                raise ScheduleValidationError(
                    [
                        f"Proposal '{proposal_id}' cannot be committed from status "
                        f"'{proposal.status.value}'."
                    ]
                )

            if proposal.base_revision != active_revision:
                doc.proposals[proposal_id] = proposal.model_copy(
                    update={"status": ProposalStatus.STALE, "resolved_at": now}
                )
                self._write_store_atomic(doc)
                raise StaleProposalError(
                    proposal_id=proposal_id,
                    expected_revision=proposal.base_revision,
                    actual_revision=active_revision,
                )

            if not proposal.validation_passed or proposal.validation_errors:
                raise ScheduleValidationError(
                    proposal.validation_errors
                    or ["Proposal must pass independent deterministic validation before commit."]
                )

            expected_state_hash = compute_schedule_state_fingerprint(proposal.proposed_state)
            if (
                not proposal.validated_state_hash
                or not proposal.validated_state_hash.strip()
            ):
                if proposal.operation in (
                    OperationType.ADD,
                    OperationType.UPDATE,
                    OperationType.REPAIR,
                    OperationType.GENERATE,
                ):
                    raise ScheduleValidationError(
                        [
                            f"Proposal '{proposal_id}' lacks the required integrity fingerprint "
                            "and must be recreated before it can be committed."
                        ]
                    )
            elif not verify_sha256_fingerprint(
                proposal.validated_state_hash, expected_state_hash
            ):
                raise ScheduleValidationError(
                    [
                        f"Proposal '{proposal_id}' failed integrity check: "
                        "stored proposed_state does not match the validated fingerprint."
                    ]
                )

            if proposal.operation == OperationType.REPAIR:
                if proposal.repair_context is None:
                    raise ScheduleValidationError(
                        [
                            f"REPAIR proposal '{proposal_id}' is missing required repair_context "
                            "and must be recreated before commit."
                        ]
                    )
                if (
                    not proposal.validated_context_hash
                    or not proposal.validated_context_hash.strip()
                ):
                    raise ScheduleValidationError(
                        [
                            f"Proposal '{proposal_id}' lacks the required repair-context integrity "
                            "fingerprint and must be recreated before it can be committed."
                        ]
                    )
                expected_ctx_hash = compute_repair_context_fingerprint(proposal.repair_context)
                if not verify_sha256_fingerprint(
                    proposal.validated_context_hash, expected_ctx_hash
                ):
                    raise ScheduleValidationError(
                        [
                            f"Proposal '{proposal_id}' failed repair-context integrity check: "
                            "stored repair_context does not match the validated context fingerprint."
                        ]
                    )
                if sorted(proposal.affected_activity_ids) != sorted(
                    proposal.repair_context.resolved_affected_activity_ids
                ):
                    raise ScheduleValidationError(
                        [
                            f"Proposal '{proposal_id}' failed repair-context integrity check: "
                            "affected_activity_ids do not match repair_context."
                        ]
                    )

            if (
                proposal.operation == OperationType.ADD
                and proposal.catalog_additions is not None
            ):
                if (
                    not proposal.validated_context_hash
                    or not proposal.validated_context_hash.strip()
                ):
                    raise ScheduleValidationError(
                        [
                            f"Proposal '{proposal_id}' introduces new catalog records but lacks "
                            "the required catalog-additions integrity fingerprint, and must be "
                            "recreated before it can be committed."
                        ]
                    )
                expected_catalog_hash = compute_catalog_additions_fingerprint(
                    proposal.catalog_additions
                )
                if not verify_sha256_fingerprint(
                    proposal.validated_context_hash, expected_catalog_hash
                ):
                    raise ScheduleValidationError(
                        [
                            f"Proposal '{proposal_id}' failed catalog-additions integrity check: "
                            "stored catalog_additions do not match the validated fingerprint."
                        ]
                    )

            if proposal.operation == OperationType.GENERATE:
                if proposal.generation_context is None:
                    raise ScheduleValidationError(
                        [
                            f"GENERATE proposal '{proposal_id}' is missing required "
                            "generation_context and must be recreated before commit."
                        ]
                    )
                if (
                    not proposal.validated_context_hash
                    or not proposal.validated_context_hash.strip()
                ):
                    raise ScheduleValidationError(
                        [
                            f"Proposal '{proposal_id}' lacks the required generation-context "
                            "integrity fingerprint and must be recreated before it can be committed."
                        ]
                    )
                expected_gen_hash = compute_generation_context_fingerprint(
                    proposal.generation_context
                )
                if not verify_sha256_fingerprint(
                    proposal.validated_context_hash, expected_gen_hash
                ):
                    raise ScheduleValidationError(
                        [
                            f"Proposal '{proposal_id}' failed generation-context integrity check: "
                            "stored generation_context does not match the validated context fingerprint."
                        ]
                    )

            new_revision = active_revision + 1
            committed_state = proposal.proposed_state.model_copy(
                deep=True,
                update={"revision_number": new_revision, "updated_at": now},
            )
            doc.active_schedule = committed_state
            doc.proposals[proposal_id] = proposal.model_copy(
                update={"status": ProposalStatus.APPROVED, "resolved_at": now}
            )

            # Mark any remaining pending proposals built against older revisions as stale.
            for other_id, other_prop in list(doc.proposals.items()):
                if (
                    other_id != proposal_id
                    and other_prop.status == ProposalStatus.PENDING
                    and other_prop.base_revision != new_revision
                ):
                    doc.proposals[other_id] = other_prop.model_copy(
                        update={"status": ProposalStatus.STALE, "resolved_at": now}
                    )

            doc.history.append(
                ChangeHistoryEntry(
                    revision_number=new_revision,
                    timestamp=now,
                    operation=proposal.operation,
                    actor=actor,
                    summary=proposal.summary,
                    proposal_id=proposal.proposal_id,
                    moved_activity_ids=list(proposal.moved_activity_ids),
                )
            )
            self._write_store_atomic(doc)
            return committed_state.model_copy(deep=True)

    def reject_proposal(self, proposal_id: str) -> ScheduleProposal:
        """Mark a pending proposal as REJECTED without changing active schedule."""
        with self._lock:
            doc = self._read_store()
            proposal = doc.proposals.get(proposal_id)
            if proposal is None:
                raise EntityNotFoundError("proposal", proposal_id)

            if proposal.status != ProposalStatus.PENDING:
                raise ScheduleValidationError(
                    [
                        f"Proposal '{proposal_id}' cannot be rejected from status "
                        f"'{proposal.status.value}'."
                    ]
                )

            rejected = proposal.model_copy(
                update={"status": ProposalStatus.REJECTED, "resolved_at": datetime.now(timezone.utc)}
            )
            doc.proposals[proposal_id] = rejected
            self._write_store_atomic(doc)
            return rejected.model_copy(deep=True)

    def list_history(self) -> list[ChangeHistoryEntry]:
        """Return change history entries sorted by chronological insertion."""
        with self._lock:
            doc = self._read_store()
            return [entry.model_copy(deep=True) for entry in doc.history]
