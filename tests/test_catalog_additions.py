"""Milestone 1b: candidate catalog additions inside one atomic proposal.

New instructors and a new external student group enter the schedule only through
`ScheduleProposal.proposed_state`. There is no active-state CRUD: either the whole
proposal commits as one revision, or the catalog and schedule are untouched.
"""

from pathlib import Path

from pydantic import ValidationError
import pytest

from zeroclash.data import build_cs_department_seed
from zeroclash.domain import (
    AddActivityRequest,
    CatalogAdditions,
    CatalogAdditionsRequest,
    DayOfWeek,
    DraftGroupRequest,
    DraftPersonRequest,
    EntityNotFoundError,
    Group,
    OperationType,
    Person,
    ProposalStatus,
    ResourceType,
    ScheduleValidationError,
    StaleProposalError,
    TimeWindow,
    institution_default_operating_windows,
)
from zeroclash.repository import LocalJsonRepository
from zeroclash.services import SchedulerService
from zeroclash.validator import validate_schedule
from zeroclash.validator.deterministic import CHECKED_CONSTRAINTS


def _make_service(tmp_path: Path) -> tuple[LocalJsonRepository, SchedulerService]:
    repo = LocalJsonRepository(tmp_path / "schedule_store.json")
    repo.initialize_if_empty(build_cs_department_seed())
    return repo, SchedulerService(repository=repo)


def _amal_request(**overrides) -> AddActivityRequest:
    """Build the canonical Amal Academy request: two new instructors + one new group."""
    payload = dict(
        title="Amal Academy Career Prep",
        person_ref="zainab",
        co_person_refs=["mahnoor"],
        group_ref="amal_cohort",
        duration_slots=4,
        required_resource_type=ResourceType.LECTURE_HALL,
        catalog_additions=CatalogAdditionsRequest(
            people=[
                DraftPersonRequest(
                    client_ref="zainab",
                    name="Miss Zainab",
                    role="visiting_faculty",
                    use_institution_default_availability=True,
                ),
                DraftPersonRequest(
                    client_ref="mahnoor",
                    name="Miss Mahnoor",
                    role="visiting_faculty",
                    use_institution_default_availability=True,
                ),
            ],
            groups=[
                DraftGroupRequest(
                    client_ref="amal_cohort",
                    name="Amal Academy Cohort",
                    size=45,
                    use_institution_default_availability=True,
                )
            ],
        ),
    )
    payload.update(overrides)
    return AddActivityRequest(**payload)


def _snapshot(repo: LocalJsonRepository) -> dict:
    """Capture everything an unsuccessful operation must leave untouched."""
    state = repo.get_active_schedule()
    return {
        "state": state.model_dump(mode="json"),
        "history": [entry.model_dump(mode="json") for entry in repo.list_history()],
    }


# --------------------------------------------------------------------------- #
# 1. Python owns every persistent ID
# --------------------------------------------------------------------------- #


def test_python_generates_stable_ids_and_the_caller_never_supplies_them(tmp_path: Path) -> None:
    """Draft entities carry only a client_ref; Python mints the persistent IDs."""
    _, service = _make_service(tmp_path)

    proposal = service.propose_add(_amal_request())

    additions = proposal.catalog_additions
    assert additions is not None
    assert len(additions.people) == 2
    assert len(additions.groups) == 1

    for person in additions.people:
        assert person.id.startswith("inst_")
        # The request-scoped client_ref is never persisted as an identity.
        assert person.id not in {"zainab", "mahnoor"}
    group = additions.groups[0]
    assert group.id.startswith("grp_")
    assert group.id != "amal_cohort"
    assert group.size == 45

    # The activity points at the generated IDs, not at the client_refs.
    activity = next(
        a for a in proposal.proposed_state.activities if a.title == "Amal Academy Career Prep"
    )
    assert activity.person_id == additions.people[0].id
    assert activity.co_person_ids == [additions.people[1].id]
    assert activity.group_id == group.id


def test_generated_ids_do_not_collide_with_the_existing_catalog(tmp_path: Path) -> None:
    """A new instructor ID is unique against every ID already in the catalog."""
    repo, service = _make_service(tmp_path)
    existing_ids = {p.id for p in repo.get_active_schedule().people} | {
        g.id for g in repo.get_active_schedule().groups
    }

    proposal = service.propose_add(_amal_request())
    additions = proposal.catalog_additions
    assert additions is not None

    new_ids = {p.id for p in additions.people} | {g.id for g in additions.groups}
    assert not (new_ids & existing_ids)
    assert len(new_ids) == 3


# --------------------------------------------------------------------------- #
# 2. Candidate validation: no invented facts, no ambiguity, no orphans
# --------------------------------------------------------------------------- #


def test_missing_instructor_availability_asks_instead_of_inventing(tmp_path: Path) -> None:
    """A draft instructor with no availability is a question, never a guess."""
    repo, service = _make_service(tmp_path)
    before = _snapshot(repo)

    request = _amal_request(
        catalog_additions=CatalogAdditionsRequest(
            people=[
                DraftPersonRequest(client_ref="zainab", name="Miss Zainab"),
                DraftPersonRequest(
                    client_ref="mahnoor",
                    name="Miss Mahnoor",
                    use_institution_default_availability=True,
                ),
            ],
            groups=[
                DraftGroupRequest(
                    client_ref="amal_cohort",
                    name="Amal Academy Cohort",
                    size=45,
                    use_institution_default_availability=True,
                )
            ],
        )
    )

    with pytest.raises(ScheduleValidationError) as exc:
        service.propose_add(request)

    message = str(exc.value)
    assert "never invents availability" in message
    assert "use_institution_default_availability=true" in message
    assert "Miss Zainab" in message
    assert _snapshot(repo) == before


def test_missing_group_availability_asks_instead_of_inventing(tmp_path: Path) -> None:
    """A draft student group with no availability is also a question."""
    repo, service = _make_service(tmp_path)
    before = _snapshot(repo)

    request = _amal_request(
        catalog_additions=CatalogAdditionsRequest(
            people=[
                DraftPersonRequest(
                    client_ref="zainab",
                    name="Miss Zainab",
                    use_institution_default_availability=True,
                ),
                DraftPersonRequest(
                    client_ref="mahnoor",
                    name="Miss Mahnoor",
                    use_institution_default_availability=True,
                ),
            ],
            groups=[
                DraftGroupRequest(client_ref="amal_cohort", name="Amal Academy Cohort", size=45)
            ],
        )
    )

    with pytest.raises(ScheduleValidationError) as exc:
        service.propose_add(request)

    assert "Amal Academy Cohort" in str(exc.value)
    assert _snapshot(repo) == before


def test_institution_default_is_applied_only_on_explicit_opt_in(tmp_path: Path) -> None:
    """The institution window is an explicit choice, and it excludes the Jummah break."""
    _, service = _make_service(tmp_path)

    proposal = service.propose_add(_amal_request())
    additions = proposal.catalog_additions
    assert additions is not None

    expected = [w.model_dump() for w in institution_default_operating_windows()]
    for person in additions.people:
        assert [w.model_dump() for w in person.availability] == expected

    friday_windows = [
        w for w in additions.groups[0].availability if w.day == DayOfWeek.FRI
    ]
    covered = {s for w in friday_windows for s in range(w.start_slot, w.end_slot)}
    assert not (covered & {10, 11, 12})


def test_explicit_availability_windows_are_honored_verbatim(tmp_path: Path) -> None:
    """Explicit windows are used exactly as given."""
    _, service = _make_service(tmp_path)
    windows = [
        TimeWindow(day=DayOfWeek.MON, start_slot=4, end_slot=12),
        TimeWindow(day=DayOfWeek.TUE, start_slot=4, end_slot=12),
    ]

    proposal = service.propose_add(
        _amal_request(
            catalog_additions=CatalogAdditionsRequest(
                people=[
                    DraftPersonRequest(
                        client_ref="zainab", name="Miss Zainab", availability=windows
                    ),
                    DraftPersonRequest(
                        client_ref="mahnoor", name="Miss Mahnoor", availability=windows
                    ),
                ],
                groups=[
                    DraftGroupRequest(
                        client_ref="amal_cohort",
                        name="Amal Academy Cohort",
                        size=45,
                        availability=windows,
                    )
                ],
            )
        )
    )

    additions = proposal.catalog_additions
    assert additions is not None
    assert [w.model_dump() for w in additions.people[0].availability] == [
        w.model_dump() for w in windows
    ]
    placement = next(
        a
        for a in proposal.proposed_state.assignments
        if a.activity_id
        == next(
            act.id
            for act in proposal.proposed_state.activities
            if act.title == "Amal Academy Career Prep"
        )
    )
    assert placement.day in (DayOfWeek.MON, DayOfWeek.TUE)
    assert placement.start_slot >= 4
    assert placement.end_slot <= 12


def test_contradictory_availability_sources_are_rejected() -> None:
    """Explicit windows and the institution default are mutually exclusive."""
    with pytest.raises(ValidationError):
        DraftPersonRequest(
            client_ref="zainab",
            name="Miss Zainab",
            availability=[TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=4)],
            use_institution_default_availability=True,
        )


def test_draft_name_matching_an_existing_instructor_is_rejected_as_ambiguous(
    tmp_path: Path,
) -> None:
    """An ambiguous name must never be silently treated as a new entity."""
    repo, service = _make_service(tmp_path)
    before = _snapshot(repo)

    request = _amal_request(
        catalog_additions=CatalogAdditionsRequest(
            people=[
                DraftPersonRequest(
                    client_ref="zainab",
                    name="dr. tariq mahmood",  # same person, different casing
                    use_institution_default_availability=True,
                ),
                DraftPersonRequest(
                    client_ref="mahnoor",
                    name="Miss Mahnoor",
                    use_institution_default_availability=True,
                ),
            ],
            groups=[
                DraftGroupRequest(
                    client_ref="amal_cohort",
                    name="Amal Academy Cohort",
                    size=45,
                    use_institution_default_availability=True,
                )
            ],
        )
    )

    with pytest.raises(ScheduleValidationError) as exc:
        service.propose_add(request)

    message = str(exc.value)
    assert "already exists" in message
    assert "inst_tariq" in message
    assert "ambiguous" in message
    assert _snapshot(repo) == before


def test_draft_group_name_matching_an_existing_section_is_rejected(tmp_path: Path) -> None:
    """The same ambiguity rule applies to student groups."""
    repo, service = _make_service(tmp_path)

    request = _amal_request(
        catalog_additions=CatalogAdditionsRequest(
            people=[
                DraftPersonRequest(
                    client_ref="zainab",
                    name="Miss Zainab",
                    use_institution_default_availability=True,
                ),
                DraftPersonRequest(
                    client_ref="mahnoor",
                    name="Miss Mahnoor",
                    use_institution_default_availability=True,
                ),
            ],
            groups=[
                DraftGroupRequest(
                    client_ref="amal_cohort",
                    name="BSCS-2A",
                    size=45,
                    use_institution_default_availability=True,
                )
            ],
        )
    )

    with pytest.raises(ScheduleValidationError) as exc:
        service.propose_add(request)
    assert "grp_bscs_2a" in str(exc.value)


def test_two_drafts_with_the_same_name_are_rejected(tmp_path: Path) -> None:
    """Duplicate names inside one request are ambiguous too."""
    _, service = _make_service(tmp_path)

    request = _amal_request(
        catalog_additions=CatalogAdditionsRequest(
            people=[
                DraftPersonRequest(
                    client_ref="zainab",
                    name="Miss Zainab",
                    use_institution_default_availability=True,
                ),
                DraftPersonRequest(
                    client_ref="mahnoor",
                    name="miss zainab",
                    use_institution_default_availability=True,
                ),
            ],
            groups=[
                DraftGroupRequest(
                    client_ref="amal_cohort",
                    name="Amal Academy Cohort",
                    size=45,
                    use_institution_default_availability=True,
                )
            ],
        )
    )

    with pytest.raises(ScheduleValidationError) as exc:
        service.propose_add(request)
    assert "two new instructors both named" in str(exc.value)


def test_duplicate_client_refs_are_rejected_by_the_request_model() -> None:
    """A repeated client_ref would make activity references ambiguous."""
    with pytest.raises(ValidationError):
        CatalogAdditionsRequest(
            people=[
                DraftPersonRequest(
                    client_ref="x", name="A", use_institution_default_availability=True
                ),
                DraftPersonRequest(
                    client_ref="x", name="B", use_institution_default_availability=True
                ),
            ]
        )


def test_orphan_draft_entities_are_rejected() -> None:
    """Every declared draft must be used by the new activity."""
    with pytest.raises(ValidationError) as exc:
        _amal_request(co_person_refs=[])
    assert "unused draft entities" in str(exc.value)


def test_invalid_group_size_is_rejected() -> None:
    """A non-positive headcount is refused at the request boundary."""
    with pytest.raises(ValidationError):
        DraftGroupRequest(
            client_ref="amal_cohort",
            name="Amal Academy Cohort",
            size=0,
            use_institution_default_availability=True,
        )


def test_invalid_activity_duration_is_rejected() -> None:
    """Duration is never defaulted or coerced into something plausible."""
    with pytest.raises(ValidationError):
        _amal_request(duration_slots=0)
    with pytest.raises(ValidationError):
        _amal_request(duration_slots=21)


def test_catalog_additions_cannot_introduce_rooms_or_equipment() -> None:
    """There is no resources field: proposals never invent rooms or equipment."""
    assert "resources" not in CatalogAdditionsRequest.model_fields
    assert "resources" not in CatalogAdditions.model_fields
    with pytest.raises(ValidationError):
        CatalogAdditionsRequest(resources=[{"id": "room_x"}])


def test_unknown_existing_instructor_id_is_still_a_reference_error(tmp_path: Path) -> None:
    """Referencing a nonexistent entity by ID stays a hard error."""
    repo, service = _make_service(tmp_path)
    before = _snapshot(repo)

    with pytest.raises(EntityNotFoundError):
        service.propose_add(
            AddActivityRequest(
                title="Ghost Instructor Class",
                person_id="inst_does_not_exist",
                group_id="grp_bscs_2a",
                duration_slots=2,
                required_resource_type=ResourceType.LECTURE_HALL,
            )
        )

    assert _snapshot(repo) == before


def test_room_capacity_shortfall_is_reported_not_worked_around(tmp_path: Path) -> None:
    """No room big enough means an honest failure, not a shrunken group."""
    repo, service = _make_service(tmp_path)
    before = _snapshot(repo)

    proposal = service.propose_add(
        _amal_request(
            catalog_additions=CatalogAdditionsRequest(
                people=[
                    DraftPersonRequest(
                        client_ref="zainab",
                        name="Miss Zainab",
                        use_institution_default_availability=True,
                    ),
                    DraftPersonRequest(
                        client_ref="mahnoor",
                        name="Miss Mahnoor",
                        use_institution_default_availability=True,
                    ),
                ],
                groups=[
                    DraftGroupRequest(
                        client_ref="amal_cohort",
                        name="Amal Academy Cohort",
                        size=5000,  # larger than any room in the catalog
                        use_institution_default_availability=True,
                    )
                ],
            )
        )
    )

    assert proposal.status == ProposalStatus.REJECTED
    assert proposal.solver_status == "INFEASIBLE"
    assert "No primary resource matches" in proposal.solver_message
    assert _snapshot(repo) == before


# --------------------------------------------------------------------------- #
# 3. Independent validator authorizes catalog changes
# --------------------------------------------------------------------------- #


def test_checked_constraints_declare_the_catalog_invariants() -> None:
    """The validator advertises the catalog invariants it enforces."""
    for name in (
        "existing_catalog_records_preserved",
        "candidate_catalog_additions_authorized",
        "no_unauthorized_resource_additions",
    ):
        assert name in CHECKED_CONSTRAINTS


def test_validator_rejects_catalog_additions_not_authorized_by_the_proposal() -> None:
    """A smuggled instructor is rejected when no CatalogAdditions authorizes it."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    candidate.people.append(
        Person(
            id="inst_smuggled",
            name="Unauthorized Person",
            availability=institution_default_operating_windows(),
        )
    )

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert not result.passed
    assert any("unauthorized new person record(s)" in err for err in result.errors)


def test_validator_rejects_an_added_resource_even_when_people_are_authorized() -> None:
    """Rooms and equipment can never be added by a proposal."""
    from zeroclash.domain import Resource

    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    candidate.resources.append(
        Resource(
            id="room_invented",
            name="Phantom Hall",
            resource_type=ResourceType.LECTURE_HALL,
            capacity=500,
            operating_hours=institution_default_operating_windows(),
        )
    )

    result = validate_schedule(
        baseline,
        candidate,
        OperationType.ADD,
        catalog_additions=CatalogAdditions(),
    )
    assert not result.passed
    assert any("unauthorized new resource record(s)" in err for err in result.errors)


def test_validator_rejects_modification_of_an_existing_catalog_record() -> None:
    """Editing an existing instructor's availability is not a scheduling change."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    candidate.people[0] = candidate.people[0].model_copy(
        update={"availability": [TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=2)]}
    )

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert not result.passed
    assert any("modified existing person record(s)" in err for err in result.errors)


def test_validator_rejects_removal_of_an_existing_catalog_record() -> None:
    """A proposal may never delete catalog records."""
    baseline = build_cs_department_seed()
    candidate = baseline.model_copy(deep=True)
    removed = candidate.groups.pop()

    result = validate_schedule(baseline, candidate, OperationType.ADD)
    assert not result.passed
    assert any(
        "removed existing student group record(s)" in err and removed.id in err
        for err in result.errors
    )


def test_validator_rejects_an_authorized_record_that_was_altered() -> None:
    """The candidate's new record must match the authorized addition byte for byte."""
    baseline = build_cs_department_seed()
    authorized = Person(
        id="inst_new",
        name="New Teacher",
        availability=institution_default_operating_windows(),
    )
    candidate = baseline.model_copy(deep=True)
    candidate.people.append(authorized.model_copy(update={"role": "tampered_role"}))

    result = validate_schedule(
        baseline,
        candidate,
        OperationType.ADD,
        catalog_additions=CatalogAdditions(people=[authorized]),
    )
    assert not result.passed
    assert any("does not match the authorized catalog addition" in err for err in result.errors)


def test_validator_rejects_orphan_authorized_records() -> None:
    """An authorized record that no new activity references would be an orphan entry."""
    baseline = build_cs_department_seed()
    authorized_group = Group(
        id="grp_orphan",
        name="Orphan Cohort",
        size=10,
        availability=institution_default_operating_windows(),
    )
    candidate = baseline.model_copy(deep=True)
    candidate.groups.append(authorized_group)

    result = validate_schedule(
        baseline,
        candidate,
        OperationType.ADD,
        catalog_additions=CatalogAdditions(groups=[authorized_group]),
    )
    assert not result.passed
    assert any("not referenced by any newly added activity" in err for err in result.errors)


def test_validator_rejects_catalog_additions_on_a_non_add_operation() -> None:
    """Only ADD may introduce catalog records."""
    baseline = build_cs_department_seed()
    authorized = Person(
        id="inst_new",
        name="New Teacher",
        availability=institution_default_operating_windows(),
    )
    candidate = baseline.model_copy(deep=True)
    candidate.people.append(authorized)

    result = validate_schedule(
        baseline,
        candidate,
        OperationType.REPAIR,
        catalog_additions=CatalogAdditions(people=[authorized]),
    )
    assert not result.passed
    assert any("only supported by the ADD operation" in err for err in result.errors)


# --------------------------------------------------------------------------- #
# 4. Fingerprint protection, stale proposals, duplicate calls, atomicity
# --------------------------------------------------------------------------- #


def test_catalog_additions_are_fingerprinted_and_tampering_is_detected(
    tmp_path: Path,
) -> None:
    """Editing stored catalog_additions after validation blocks the commit."""
    repo, service = _make_service(tmp_path)
    proposal = service.propose_add(_amal_request())
    assert proposal.validated_context_hash

    stored = repo.get_proposal(proposal.proposal_id)
    additions = stored.catalog_additions
    assert additions is not None
    tampered_group = additions.groups[0].model_copy(update={"size": 500})
    repo.save_proposal(
        stored.model_copy(
            update={
                "catalog_additions": additions.model_copy(update={"groups": [tampered_group]})
            }
        )
    )

    before = _snapshot(repo)

    # Layer 1: the service re-validates the stored candidate against live state, so the
    # tampered record no longer matches the authorization it claims.
    with pytest.raises(ScheduleValidationError) as exc:
        service.approve_proposal(proposal.proposal_id, actor="pytest")
    assert "does not match the authorized catalog addition" in str(exc.value)
    assert _snapshot(repo) == before

    # Layer 2: the repository's own fingerprint gate blocks the same commit even when
    # the service's live re-validation is bypassed entirely.
    with pytest.raises(ScheduleValidationError) as repo_exc:
        repo.commit_proposal(proposal.proposal_id, actor="pytest")
    assert "catalog-additions integrity check" in str(repo_exc.value)
    assert _snapshot(repo) == before


def test_missing_catalog_fingerprint_blocks_the_commit(tmp_path: Path) -> None:
    """A proposal introducing catalog records cannot commit without its fingerprint."""
    repo, service = _make_service(tmp_path)
    proposal = service.propose_add(_amal_request())

    stored = repo.get_proposal(proposal.proposal_id)
    repo.save_proposal(stored.model_copy(update={"validated_context_hash": None}))

    before = _snapshot(repo)
    with pytest.raises(ScheduleValidationError) as exc:
        service.approve_proposal(proposal.proposal_id, actor="pytest")
    assert "catalog-additions integrity fingerprint" in str(exc.value)
    assert _snapshot(repo) == before


def test_stale_catalog_proposal_never_commits(tmp_path: Path) -> None:
    """A revision committed underneath the proposal invalidates it."""
    repo, service = _make_service(tmp_path)
    first = service.propose_add(_amal_request())

    # Commit an unrelated change so the active revision moves on.
    unrelated = service.propose_add(
        AddActivityRequest(
            title="Unrelated Extra Lecture",
            person_id="inst_ayesha",
            group_id="grp_bscs_4a",
            duration_slots=2,
            required_resource_type=ResourceType.LECTURE_HALL,
        )
    )
    service.approve_proposal(unrelated.proposal_id, actor="pytest")

    before = _snapshot(repo)
    with pytest.raises(StaleProposalError):
        service.approve_proposal(first.proposal_id, actor="pytest")

    assert repo.get_proposal(first.proposal_id).status == ProposalStatus.STALE
    after = _snapshot(repo)
    assert after["state"] == before["state"]
    # No new instructor or group leaked into the active catalog.
    assert len(repo.get_active_schedule().people) == 5
    assert len(repo.get_active_schedule().groups) == 3


def test_duplicate_commit_of_the_same_proposal_is_refused(tmp_path: Path) -> None:
    """A second approve call cannot double-apply the catalog additions."""
    repo, service = _make_service(tmp_path)
    proposal = service.propose_add(_amal_request())

    committed = service.approve_proposal(proposal.proposal_id, actor="pytest")
    assert committed.revision_number == 2
    assert len(committed.people) == 7

    before = _snapshot(repo)
    with pytest.raises(ScheduleValidationError):
        service.approve_proposal(proposal.proposal_id, actor="pytest")

    assert _snapshot(repo) == before
    assert len(repo.get_active_schedule().people) == 7


def test_requesting_the_same_additions_twice_creates_two_distinct_id_sets(
    tmp_path: Path,
) -> None:
    """Two separate proposals never reuse generated IDs, so neither can collide."""
    _, service = _make_service(tmp_path)

    first = service.propose_add(_amal_request())
    second = service.propose_add(_amal_request(title="Amal Academy Career Prep II"))

    first_ids = {p.id for p in first.catalog_additions.people}
    second_ids = {p.id for p in second.catalog_additions.people}
    assert not (first_ids & second_ids)


def test_state_fingerprint_tampering_still_blocks_the_commit(tmp_path: Path) -> None:
    """The proposed_state fingerprint guard keeps working for catalog proposals."""
    repo, service = _make_service(tmp_path)
    proposal = service.propose_add(_amal_request())

    stored = repo.get_proposal(proposal.proposal_id)
    tampered_state = stored.proposed_state.model_copy(deep=True)
    tampered_state.groups[-1] = tampered_state.groups[-1].model_copy(update={"size": 999})
    repo.save_proposal(stored.model_copy(update={"proposed_state": tampered_state}))

    before = _snapshot(repo)
    with pytest.raises(ScheduleValidationError) as exc:
        service.approve_proposal(proposal.proposal_id, actor="pytest")
    assert "integrity check" in str(exc.value)
    assert _snapshot(repo) == before


def test_rejected_proposal_leaves_no_catalog_trace(tmp_path: Path) -> None:
    """A rejected proposal never reaches the active catalog."""
    repo, service = _make_service(tmp_path)
    before = _snapshot(repo)

    proposal = service.propose_add(
        _amal_request(
            catalog_additions=CatalogAdditionsRequest(
                people=[
                    DraftPersonRequest(
                        client_ref="zainab",
                        name="Miss Zainab",
                        availability=[
                            TimeWindow(day=DayOfWeek.MON, start_slot=0, end_slot=2)
                        ],
                    ),
                    DraftPersonRequest(
                        client_ref="mahnoor",
                        name="Miss Mahnoor",
                        availability=[
                            TimeWindow(day=DayOfWeek.TUE, start_slot=0, end_slot=2)
                        ],
                    ),
                ],
                groups=[
                    DraftGroupRequest(
                        client_ref="amal_cohort",
                        name="Amal Academy Cohort",
                        size=45,
                        use_institution_default_availability=True,
                    )
                ],
            )
        )
    )

    assert proposal.status == ProposalStatus.REJECTED
    assert proposal.solver_status == "INFEASIBLE"
    assert _snapshot(repo) == before
    assert service.repository.get_active_schedule().people == build_cs_department_seed().people
