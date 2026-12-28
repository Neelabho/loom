"""The statements of observed access (docs/architecture/document-sources.md, Observed
access): `loom.knowledge_source_presenters`, one row per (org, source id, person),
replaced by a higher version, of each person who presents their own connected account to
an observed source; `loom.knowledge_presenter_listing`, the items each listing of a
presenter held; and `loom.knowledge_presenter_sets`, the distinct presenter sets a mirror's
observed copies name.

`presenter_row` builds every column of a row, the one builder a write goes through. A
read takes a person's own rows (`own_rows`), every row of one source (`source_rows`), or
counts the people who present to one source (`joined_count`); each decides what a person
may do or read, so they run as decision reads with sequential consistency, which finds a
row a write committed a moment ago on another replica. A listing is written a page at a
time under its pass id (`listing_row`, `write_listing`); the source's current listings,
the `complete_pass` of each presenting row, are read back whole, grouped by address, off
one streamed response (`current_addresses`), and the addresses one listing held that a
later one did not (`dropped_addresses`). A source's presenter and listing rows leave with
it (`delete_of_source`); its presenter sets stay with the mirror, whose other observed
sources may name them."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Final

from server.core.ch import decision_reads, own_write_reads, query_tag
from server.core.ch_stream import stream_rows
from server.core.ch_writes import committed_insert_settings
from server.core.datetimes import as_aware_utc
from server.core.repo_base import _CHClient, _default_client
from server.knowledge.domain.observed import (
    JOINED_STATES,
    FirstListingState,
    ListedAddress,
    PresenterState,
)

TABLE: Final = "loom.knowledge_source_presenters"
LISTING_TABLE: Final = "loom.knowledge_presenter_listing"
SETS_TABLE: Final = "loom.knowledge_presenter_sets"
# What `last_complete_listing_at` holds before a presenter's first complete listing.
NEVER: Final = datetime(1970, 1, 1, tzinfo=UTC)


@dataclass(frozen=True, slots=True)
class PresenterRow:
    """Every column of a presenter row but the identity tuple's agent, user and session,
    which `_columns` fills. `namespace` is the source's, `person` the person's login
    handle."""

    org: str
    namespace: str
    source_id: str
    person: str
    connection_id: str
    consented_at: datetime
    notice_version: int
    state: str
    version: int
    single_presenter_opt_in: bool = False
    opt_in_spaces: tuple[str, ...] = field(default_factory=tuple)
    first_listing_state: str = FirstListingState.IN_PROGRESS
    complete_pass: str = ""
    last_complete_listing_at: datetime = NEVER
    listing_failed_at: datetime | None = None
    # Of the current listing, as the pass that last counted it: the items stored for the
    # presenter, and those held back because only they list them and they did not opt in.
    readable_count: int = 0
    held_back_count: int = 0


def presenter_row(
    org: str,
    namespace: str,
    source_id: str,
    person: str,
    *,
    connection_id: str,
    consented_at: datetime,
    notice_version: int,
    version: int,
    state: str = PresenterState.PRESENTING,
    single_presenter_opt_in: bool = False,
    opt_in_spaces: Sequence[str] = (),
) -> PresenterRow:
    """A presenter row of `person` on the source, as a present writes it: no listing yet
    (`first_listing_state` in progress, never listed), its opt-in spaces sorted without
    repeats."""
    return PresenterRow(
        org=org,
        namespace=namespace,
        source_id=source_id,
        person=person,
        connection_id=connection_id,
        consented_at=consented_at,
        notice_version=notice_version,
        state=str(state),
        version=version,
        single_presenter_opt_in=single_presenter_opt_in,
        opt_in_spaces=tuple(sorted(set(opt_in_spaces))),
    )


def _columns(row: PresenterRow) -> dict[str, Any]:
    """Every column of the table for `row`; `user_id` names its person, as the identity
    tuple does, and no agent or session writes one."""
    values = asdict(row)
    values["opt_in_spaces"] = list(row.opt_in_spaces)
    values["single_presenter_opt_in"] = int(row.single_presenter_opt_in)
    values["state"] = str(row.state)
    values["first_listing_state"] = str(row.first_listing_state)
    return {**values, "agent": "-", "user_id": row.person, "session_id": "-"}


async def write(rows: Sequence[PresenterRow], *, ch: _CHClient | None = None) -> None:
    """Store `rows`, committed before this returns, so the next read on any replica finds
    them."""
    if not rows:
        return
    await (ch or _default_client()).insert(
        TABLE, [_columns(r) for r in rows], settings=committed_insert_settings()
    )


_SELECTED: Final = (
    "namespace, source_id, person, connection_id, consented_at, notice_version, state, "
    "version, single_presenter_opt_in, opt_in_spaces, first_listing_state, complete_pass, "
    "last_complete_listing_at, listing_failed_at, readable_count, held_back_count"
)


def _row(org: str, r: dict[str, Any]) -> PresenterRow:
    """A stored row; its times aware UTC, as ClickHouse reads them back naive."""
    return PresenterRow(
        org=org,
        namespace=str(r["namespace"]),
        source_id=str(r["source_id"]),
        person=str(r["person"]),
        connection_id=str(r["connection_id"]),
        consented_at=as_aware_utc(r["consented_at"]),
        notice_version=int(r["notice_version"]),
        state=str(r["state"]),
        version=int(r["version"]),
        single_presenter_opt_in=bool(r["single_presenter_opt_in"]),
        opt_in_spaces=tuple(r["opt_in_spaces"] or ()),
        first_listing_state=str(r["first_listing_state"]),
        complete_pass=str(r["complete_pass"]),
        last_complete_listing_at=as_aware_utc(r["last_complete_listing_at"]),
        listing_failed_at=as_aware_utc(r["listing_failed_at"]),
        readable_count=int(r["readable_count"]),
        held_back_count=int(r["held_back_count"]),
    )


async def own_rows(
    org: str,
    source_ids: Collection[str],
    persons: Collection[str],
    *,
    ch: _CHClient | None = None,
) -> dict[str, PresenterRow]:
    """The latest row of each of `source_ids` that one of `persons` holds, by source id:
    a person's own rows, read on the sort key. None of either reads nothing."""
    if not source_ids or not persons:
        return {}
    with query_tag("knowledge.presenters.own"), decision_reads(), own_write_reads():
        found = await (ch or _default_client()).query_all(
            f"SELECT {_SELECTED} FROM {TABLE} FINAL WHERE org = {{org:String}} "
            "AND source_id IN {ids:Array(String)} AND person IN {persons:Array(String)} "
            "ORDER BY source_id, version DESC LIMIT 1 BY source_id",
            params={"org": org, "ids": sorted(source_ids), "persons": sorted(persons)},
        )
    return {str(r["source_id"]): _row(org, r) for r in found}


async def source_rows(
    org: str, source_id: str, *, ch: _CHClient | None = None
) -> list[PresenterRow]:
    """The latest row of every person who ever presented to the source, stopped ones
    included, by person: what a listing pass reads, on the sort key's prefix."""
    with query_tag("knowledge.presenters.source"), decision_reads(), own_write_reads():
        found = await (ch or _default_client()).query_all(
            f"SELECT {_SELECTED} FROM {TABLE} FINAL WHERE org = {{org:String}} "
            "AND source_id = {id:String} ORDER BY person",
            params={"org": org, "id": source_id},
        )
    return [_row(org, r) for r in found]


async def joined_count(
    org: str, source_id: str, *, besides: str, ch: _CHClient | None = None
) -> int:
    """How many people other than `besides` present to the source: rows in one of
    `JOINED_STATES`, read on the sort key's prefix."""
    with query_tag("knowledge.presenters.count"), decision_reads(), own_write_reads():
        row = await (ch or _default_client()).query_one(
            f"SELECT count() AS n FROM {TABLE} FINAL WHERE org = {{org:String}} "
            "AND source_id = {id:String} AND person != {besides:String} "
            "AND state IN {joined:Array(String)}",
            params={
                "org": org,
                "id": source_id,
                "besides": besides,
                "joined": sorted(str(s) for s in JOINED_STATES),
            },
        )
    return int(row["n"]) if row else 0


@dataclass(frozen=True, slots=True)
class ListingRow:
    """One item one listing of a presenter held: its address as the kind's sync writes
    it and its last edit (None when the upstream gave none)."""

    org: str
    namespace: str
    source_id: str
    presenter: str
    pass_id: str
    address: str
    edited_at: datetime | None
    listed_at: datetime


def _listing_columns(row: ListingRow) -> dict[str, Any]:
    """Every column of the listing table for `row`; `user_id` names the presenter."""
    return {**asdict(row), "agent": "-", "user_id": row.presenter, "session_id": "-"}


async def write_listing(rows: Sequence[ListingRow], *, ch: _CHClient | None = None) -> None:
    """Store a page of a listing, committed before this returns: the pass moves the
    presenter's pointer to it only once every page is in."""
    if not rows:
        return
    await (ch or _default_client()).insert(
        LISTING_TABLE, [_listing_columns(r) for r in rows], settings=committed_insert_settings()
    )


_EPOCH: Final = datetime(1970, 1, 1, tzinfo=UTC)
# Each presenting person's current listing: the pass id their row names, on the presenter
# table's sort key, so no list of pass ids travels with the statement.
_CURRENT_PASSES: Final = (
    f"SELECT person, complete_pass FROM {TABLE} FINAL WHERE org = {{org:String}} "
    "AND source_id = {id:String} AND state = {presenting:String} AND complete_pass != ''"
)


async def current_addresses(
    org: str, source_id: str, *, ch: _CHClient | None = None
) -> list[ListedAddress]:
    """Every address the source's current listings hold, in address order, each with the
    presenters whose listing holds it, sorted, its latest edit and the presenter who
    listed it first. A presenter's current listing is the `complete_pass` of their row
    while they present, read in the same statement with sequential consistency, so the
    pointers a pass just moved count. One statement groups those rows by address, read
    on the listing table's sort key and once, off one streamed response, never paged;
    an equal presenter list is held once however many items share it."""
    lists: dict[tuple[str, ...], tuple[str, ...]] = {}
    found: list[ListedAddress] = []
    with query_tag("knowledge.presenters.listed"), decision_reads(), own_write_reads():
        rows = stream_rows(
            ch or _default_client(),
            "SELECT address, arraySort(groupUniqArray(presenter)) AS presenters, "
            "toUnixTimestamp64Milli(max(edited_at)) AS edited_ms, "
            "argMin(presenter, listed_at) AS first "
            f"FROM {LISTING_TABLE} WHERE org = {{org:String}} AND source_id = {{id:String}} "
            f"AND (presenter, pass_id) IN ({_CURRENT_PASSES}) "
            "GROUP BY address ORDER BY address",
            {"org": org, "id": source_id, "presenting": str(PresenterState.PRESENTING)},
        )
        async for r in rows:
            members = tuple(str(p) for p in r["presenters"])
            ms = r["edited_ms"]
            found.append(
                ListedAddress(
                    address=str(r["address"]),
                    presenters=lists.setdefault(members, members),
                    edited_at=None if ms is None else _EPOCH + timedelta(milliseconds=int(ms)),
                    first=str(r["first"]),
                )
            )
    return found


async def dropped_addresses(
    org: str,
    source_id: str,
    presenter: str,
    *,
    before: str,
    now: str,
    after: str = "",
    limit: int,
    ch: _CHClient | None = None,
) -> list[str]:
    """The next `limit` addresses after `after`, in order, that the presenter's listing
    `before` held and their listing `now` does not: what a lookup decides for a kind
    whose listing is not a complete enumeration. Read with sequential consistency: the
    pass wrote listing `now` a moment ago."""
    with query_tag("knowledge.presenters.dropped"), decision_reads(), own_write_reads():
        found = await (ch or _default_client()).query_all(
            f"SELECT address FROM {LISTING_TABLE} WHERE org = {{org:String}} "
            "AND source_id = {id:String} AND presenter = {presenter:String} "
            "AND pass_id = {before:String} AND address > {after:String} "
            f"AND address NOT IN (SELECT address FROM {LISTING_TABLE} "
            "WHERE org = {org:String} AND source_id = {id:String} "
            "AND presenter = {presenter:String} AND pass_id = {now:String}) "
            "ORDER BY address LIMIT {limit:UInt32}",
            params={
                "org": org,
                "id": source_id,
                "presenter": presenter,
                "before": before,
                "now": now,
                "after": after,
                "limit": limit,
            },
        )
    return [str(r["address"]) for r in found]


async def known_sets(
    org: str, mirror: str, set_ids: Collection[str], *, ch: _CHClient | None = None
) -> set[str]:
    """The ids among `set_ids` the mirror holds a presenter set of."""
    if not set_ids:
        return set()
    with query_tag("knowledge.presenters.sets"), decision_reads(), own_write_reads():
        found = await (ch or _default_client()).query_all(
            f"SELECT DISTINCT set_id FROM {SETS_TABLE} WHERE org = {{org:String}} "
            "AND mirror = {mirror:String} AND set_id IN {ids:Array(String)}",
            params={"org": org, "mirror": mirror, "ids": sorted(set_ids)},
        )
    return {str(r["set_id"]) for r in found}


async def write_sets(
    org: str,
    mirror: str,
    sets: Mapping[str, Iterable[str]],
    *,
    at: datetime,
    ch: _CHClient | None = None,
) -> None:
    """Store each presenter set of `sets` (set id -> its members) under the mirror,
    committed before this returns, so a copy written to name one finds it."""
    if not sets:
        return
    rows = [
        {
            "org": org,
            "mirror": mirror,
            "set_id": set_id,
            "agent": "-",
            "user_id": "-",
            "session_id": "-",
            "presenters": sorted(set(members)),
            "created_at": at,
        }
        for set_id, members in sorted(sets.items())
    ]
    await (ch or _default_client()).insert(SETS_TABLE, rows, settings=committed_insert_settings())


async def delete_of_source(org: str, source_id: str, *, ch: _CHClient | None = None) -> None:
    """Delete every version of the source's presenter rows and every listing of it: who
    presented to it, their connection ids, listing times and what each listing held
    leave with the source. A lightweight delete on each sort key's prefix, applied on
    every replica before this returns. The presenter sets stay: they are keyed by the
    mirror, whose other observed sources' copies may name them, and a person's or the
    mirror namespace's erasure deletes them."""
    client = ch or _default_client()
    for table in (TABLE, LISTING_TABLE):
        await client.execute(
            f"DELETE FROM {table} WHERE org = {{org:String}} AND source_id = {{id:String}}",
            params={"org": org, "id": source_id},
            settings={"lightweight_deletes_sync": 2},
        )


__all__ = [
    "LISTING_TABLE",
    "NEVER",
    "SETS_TABLE",
    "TABLE",
    "ListingRow",
    "PresenterRow",
    "current_addresses",
    "delete_of_source",
    "dropped_addresses",
    "joined_count",
    "known_sets",
    "own_rows",
    "presenter_row",
    "source_rows",
    "write",
    "write_listing",
    "write_sets",
]
