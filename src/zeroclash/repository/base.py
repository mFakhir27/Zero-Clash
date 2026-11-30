"""Abstract repository contract decoupling business logic from storage backends."""

from abc import ABC, abstractmethod
from pathlib import Path

from zeroclash.domain.models import (
    ChangeHistoryEntry,
    ScheduleProposal,
    ScheduleState,
)


class ScheduleRepository(ABC):
    """Persistence contract for schedules, proposals, and revision history."""

    @abstractmethod
    def migrate_if_needed(self) -> int:
        """Upgrade a stored record written by an older schema version, idempotently.

        Must leave active schedule data unchanged, invalidate any pending proposal whose
        integrity fingerprint predates the schema change, and append exactly one audit
        entry. Returns the number of pending proposals invalidated (0 when already current).
        """

    @abstractmethod
    def initialize_if_empty(self, seed_state: ScheduleState) -> ScheduleState:
        """Seed the repository only if no active schedule exists yet."""

    @abstractmethod
    def backup_store(self) -> Path | None:
        """Snapshot the current record so a destructive replacement stays recoverable.

        Returns the backup location, or None when nothing is stored yet.
        """

    @abstractmethod
    def describe_existing_workspace(self) -> dict[str, object] | None:
        """Summarize the stored institution without modifying it, or None if empty."""

    @abstractmethod
    def initialize_workspace(
        self,
        workspace_state: ScheduleState,
        actor: str = "human",
        summary: str = "Created a new institution workspace.",
    ) -> tuple[ScheduleState, Path | None]:
        """Replace the active schedule with a new institution workspace at revision 1.

        Must back up the previous record first, keep the change history append-only, and
        mark every pending proposal stale. Returns the committed state and the backup
        path (None when nothing was stored).
        """

    @abstractmethod
    def set_automatic_substitution(
        self,
        permitted_requirement_ids: set[str],
        actor: str = "human",
    ) -> ScheduleState:
        """Record which subjects permit automatic substitution, as a new audited revision."""

    @abstractmethod
    def reset_to_seed(
        self,
        seed_state: ScheduleState,
        actor: str = "human",
    ) -> ScheduleState:
        """Reset the active schedule back to revision 1 seed state and mark pending proposals stale."""

    @abstractmethod
    def reset_to_unscheduled_catalog(self, actor: str = "human") -> ScheduleState:
        """Keep the academic catalog and all entities but clear every assignment.

        Produces the "zero timetable, full catalog" starting point used to demonstrate
        complete timetable generation without destroying the department's course,
        faculty, section, or room definitions.
        """

    @abstractmethod
    def get_active_schedule(self) -> ScheduleState:
        """Return the currently active committed schedule state."""

    @abstractmethod
    def save_proposal(self, proposal: ScheduleProposal) -> ScheduleProposal:
        """Persist a newly created proposal."""

    @abstractmethod
    def get_proposal(self, proposal_id: str) -> ScheduleProposal:
        """Fetch a proposal by its unique identifier."""

    @abstractmethod
    def commit_proposal(
        self,
        proposal_id: str,
        actor: str = "human",
    ) -> ScheduleState:
        """Verify proposal freshness and validation, commit next revision, and record history."""

    @abstractmethod
    def reject_proposal(self, proposal_id: str) -> ScheduleProposal:
        """Mark a pending proposal as rejected without altering the active schedule."""

    @abstractmethod
    def list_history(self) -> list[ChangeHistoryEntry]:
        """Return schedule revision history entries in chronological order."""
