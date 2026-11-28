"""Domain-specific exceptions for ZeroClash."""


class ZeroClashError(Exception):
    """Base exception for ZeroClash domain and repository errors."""


class StaleProposalError(ZeroClashError):
    """Raised when committing a proposal whose base_revision no longer matches active state."""

    def __init__(
        self,
        proposal_id: str,
        expected_revision: int,
        actual_revision: int,
    ) -> None:
        self.proposal_id = proposal_id
        self.expected_revision = expected_revision
        self.actual_revision = actual_revision
        super().__init__(
            f"Proposal '{proposal_id}' is stale: built on revision {expected_revision}, "
            f"but active schedule is at revision {actual_revision}."
        )


class EntityNotFoundError(ZeroClashError):
    """Raised when a referenced person, group, resource, activity, or proposal is missing."""

    def __init__(self, entity_type: str, entity_id: str) -> None:
        self.entity_type = entity_type
        self.entity_id = entity_id
        super().__init__(f"{entity_type.capitalize()} '{entity_id}' was not found.")


class ScheduleValidationError(ZeroClashError):
    """Raised when a schedule or proposal state fails deterministic validation or lifecycle checks."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        joined = "; ".join(errors) if errors else "Schedule validation failed."
        super().__init__(joined)
