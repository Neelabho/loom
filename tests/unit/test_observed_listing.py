"""The listing pass of an observed source (server/knowledge/app/observed_listing.py), on a
kind fake that lists each person's own items, over in-memory presenter, listing and set
tables.

A defect these fail on: a presenter listed before they are due, or not at once on their
first listing; a person who left or was deactivated whose account still sends a request,
or a failed standing read that changes their row; a failed or empty listing that moves
the presenter's pointer, or retires what they listed; an item stored twice, fetched
through someone who did not list it, or named by a set that was not interned first; a
copy whose set did not change rewritten, or one whose set changed fetched again; a copy
whose revision changed keeping a presenter who lost it while its fetch is given up; an
item one person opens stored without their opt-in; an item a non-enumerating listing
dropped removed while a lookup still opens it; a copy kept once nobody presents; a
presenter who left while their listing was not due still counting toward an item; a stop
raised inside a listing that reaches the pass wrapped, or after which it still writes;
an item one person opens stored by their opt-in while the source does not offer it; a
pass that writes over a present or stop made since it read the row; a waiting presenter
admitted past what the rate lists, or out of the order they presented; a request drawn on
a budget other than the presenter's own connection's, or a listing's requests counted
other than as drawn; a listing no presenter row names left behind, or a current one
deleted; a cadence the rate cannot meet, or one past half the listing bound, taken.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import time
from collections.abc import AsyncIterator, Iterator, Mapping
from contextvars import ContextVar
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from server.clients import notion as notion_client
from server.clients import upstream_draw
from server.code.app.index.pass_budget import PassBudget
from server.core.errors import ValidationError
from server.knowledge.app import connected_accounts, native_write, presenters
from server.knowledge.app import observed_listing as listing
from server.knowledge.app import source_sync as sync
from server.knowledge.app import source_sync_mirror as mirror_turn
from server.knowledge.domain import access_list, observed
from server.knowledge.domain import sources as domain
from server.knowledge.domain.kinds import ListedItem, NativeDocument
from server.knowledge.domain.kinds.base import SINGLE_PRESENTER_OFFER
from server.knowledge.store import presenters as store
from server.settings import settings
from server.workers import pass_context

ORG = "acme"
SID = "5d1b7c1e-8f0a-4d63-9a51-0d1f2b3c4d5e"
MIRROR = "acl-0123456789abcdef01234567"
A, B, C = "a@example.com", "b@example.com", "c@example.com"
WIKI = domain.KnowledgeSource(
    org=ORG,
    namespace="support",
    name="team-wiki",
    kind="notion",
    source_id=SID,
    access=domain.OBSERVED_ACCESS,
    mirror=MIRROR,
)
EDITED = datetime(2026, 12, 1, 9, tzinfo=UTC)


def _page(n: int) -> str:
    return f"https://www.example.com/page-{n:032x}"


def _item_id(address: str) -> str:
    return address.rsplit("-", 1)[1]


# The draw scope a presenter's requests run in, as the pass opened it.
_DRAWING: ContextVar[SimpleNamespace] = ContextVar("drawing")


def _drawn() -> None:
    """One request drawn in the open scope, as every upstream call draws one."""
    _DRAWING.get().drawn += 1


@dataclasses.dataclass
class Kind:
    """The kind fake: what each person's own account opens, and what it answered."""

    opens: dict[str, list[ListedItem]] = dataclasses.field(default_factory=dict)
    complete_enumeration: bool = True
    page_size: int = 100
    failing: set[str] = dataclasses.field(default_factory=set)
    lookups: dict[str, bool] = dataclasses.field(default_factory=dict)
    lookup_fails: bool = False
    private: dict[str, bool | None] = dataclasses.field(default_factory=dict)
    # What a fetch of an address raises.
    fetch_raises: dict[str, Exception] = dataclasses.field(default_factory=dict)
    # Each request by person: ("list" | "lookup" | "fetch", address).
    calls: list[tuple[str, str, str]] = dataclasses.field(default_factory=list)

    async def _items(self, person: str) -> AsyncIterator[ListedItem]:
        self.calls.append((person, "list", ""))
        _drawn()
        if person in self.failing:
            raise RuntimeError("the listing failed")
        for item in self.opens.get(person, []):
            yield item

    def list_for(self, presenter_conn: Any) -> AsyncIterator[ListedItem]:
        return self._items(presenter_conn.person)

    async def lookup(self, presenter_conn: Any, address: str) -> bool:
        self.calls.append((presenter_conn.person, "lookup", address))
        _drawn()
        if self.lookup_fails:
            raise RuntimeError("the lookup failed")
        return self.lookups.get(address, False)

    def private_to_one(self, item: ListedItem) -> bool | None:
        return self.private.get(item.address)

    async def fetch(self, presenter_conn: Any, address: str) -> NativeDocument:
        self.calls.append((presenter_conn.person, "fetch", address))
        _drawn()
        if address in self.fetch_raises:
            raise self.fetch_raises[address]
        return NativeDocument(
            source_uri=address,
            item_id=_item_id(address),
            title="Page",
            text="text",
            link=address,
            tags=(),
            revision=EDITED.isoformat(),
            ingested_format="markdown",
            modified_at=EDITED,
            created_at=None,
            author="",
            author_kind="person",
            status="current",
            item_type="page",
            turn_map=None,
            access=None,
            counts={},
        )

    def item_id(self, address: str) -> str | None:
        return _item_id(address)

    def requested(self, person: str) -> list[tuple[str, str]]:
        return [(what, address) for who, what, address in self.calls if who == person]


@dataclasses.dataclass
class World:
    """The tables the pass reads and writes, and what it did."""

    kind: Kind = dataclasses.field(default_factory=Kind)
    rows: dict[str, store.PresenterRow] = dataclasses.field(default_factory=dict)
    listing: list[store.ListingRow] = dataclasses.field(default_factory=list)
    sets: dict[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    copies: list[dict[str, str]] = dataclasses.field(default_factory=list)
    # Who still presents: True, False (left), or None (the read failed).
    standing: dict[str, bool | None] = dataclasses.field(default_factory=dict)
    # The order the pass interned sets, rewrote lists and wrote copies in.
    events: list[tuple[str, Any]] = dataclasses.field(default_factory=list)
    retired_with: list[dict[str, str]] = dataclasses.field(default_factory=list)
    draws: list[str] = dataclasses.field(default_factory=list)
    # A present or stop the person makes while the pass runs, by person.
    meanwhile: dict[str, store.PresenterRow] = dataclasses.field(default_factory=dict)
    reads: int = 0
    # Each delete of superseded listings: the time it was given, and the pointers it saw.
    deletes: list[tuple[datetime, dict[str, str]]] = dataclasses.field(default_factory=list)


def _row(person: str, **kw: Any) -> store.PresenterRow:
    row = store.presenter_row(
        ORG,
        "support",
        SID,
        person,
        connection_id=f"conn-{person[0]}",
        consented_at=datetime(2026, 12, 1, tzinfo=UTC),
        notice_version=observed.NOTICE_VERSION,
        version=5,
    )
    return dataclasses.replace(row, **kw)


def _complete(person: str, pass_id: str, ago: timedelta, **kw: Any) -> store.PresenterRow:
    return _row(
        person,
        first_listing_state="complete",
        complete_pass=pass_id,
        last_complete_listing_at=datetime.now(UTC) - ago,
        **kw,
    )


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()
    monkeypatch.setattr(settings, "knowledge_source_acl_stale_seconds", 3600)
    monkeypatch.setattr(settings, "knowledge_source_sync_interval_seconds", 900)
    monkeypatch.setattr(listing, "adapter_for", lambda src: w.kind)

    async def _source_rows(org: str, source_id: str, **_: Any) -> list[store.PresenterRow]:
        w.reads += 1
        if w.reads > 1 and w.meanwhile:
            w.rows |= w.meanwhile
            w.meanwhile = {}
        return [w.rows[p] for p in sorted(w.rows)]

    async def _write(rows: list[store.PresenterRow], **_: Any) -> None:
        for r in rows:
            w.rows[r.person] = r

    async def _write_listing(rows: list[store.ListingRow], **_: Any) -> None:
        w.listing.extend(rows)

    async def _current(org: str, source_id: str, **_: Any) -> list[observed.ListedAddress]:
        # Each presenting person's `complete_pass`, read with the rows the pass wrote.
        current = {
            r.person: r.complete_pass
            for r in w.rows.values()
            if r.state == observed.PresenterState.PRESENTING and r.complete_pass
        }
        held = [r for r in w.listing if current.get(r.presenter) == r.pass_id]
        out = []
        for address in sorted({r.address for r in held}):
            rows = [r for r in held if r.address == address]
            edits = [r.edited_at for r in rows if r.edited_at is not None]
            members = tuple(sorted({r.presenter for r in rows}))
            out.append(
                observed.ListedAddress(
                    address,
                    members,
                    observed.presenter_set_id(members),
                    max(edits) if edits else None,
                    min(rows, key=lambda r: (r.listed_at, r.presenter)).presenter,
                )
            )
        return out

    async def _delete_superseded(org: str, source_id: str, *, before: datetime) -> int:
        # Every listing begun before `before` that no presenting or waiting row names.
        kept = {
            r.person: r.complete_pass
            for r in w.rows.values()
            if observed.joined(r.state) and r.complete_pass
        }
        w.deletes.append((before, dict(kept)))
        gone = {
            r.pass_id
            for r in w.listing
            if r.listed_at < before and kept.get(r.presenter) != r.pass_id
        }
        w.listing = [r for r in w.listing if r.pass_id not in gone]
        return len(gone)

    async def _tally(
        org: str, source_id: str, *, fresh_from: datetime, now: datetime, besides: str = ""
    ) -> store.Tally:
        rows = [r for r in w.rows.values() if r.person != besides]
        presenting = [r for r in rows if r.state == observed.PresenterState.PRESENTING]
        waiting = [r for r in rows if r.state == observed.PresenterState.WAITING]
        return store.Tally(
            presenting=len(presenting),
            waiting=len(waiting),
            fresh=sum(
                bool(r.complete_pass) and fresh_from <= r.last_complete_listing_at <= now
                for r in presenting
            ),
            in_progress=sum(not r.complete_pass for r in presenting),
            listing_requests=max(
                (r.listing_requests for r in rows if observed.joined(r.state)), default=0
            ),
            waiting_since=min((r.consented_at for r in waiting), default=None),
        )

    async def _dropped(
        org: str,
        source_id: str,
        presenter: str,
        *,
        before: str,
        now: str,
        after: str = "",
        limit: int,
    ) -> list[str]:
        def of(pass_id: str) -> set[str]:
            return {
                r.address for r in w.listing if r.presenter == presenter and r.pass_id == pass_id
            }

        return sorted(a for a in of(before) - of(now) if a > after)[:limit]

    async def _known(org: str, mirror: str, ids: Any) -> set[str]:
        return {i for i in ids if i in w.sets}

    async def _write_sets(org: str, mirror: str, sets: Mapping[str, Any], *, at: Any) -> None:
        for set_id, members in sets.items():
            w.events.append(("set", set_id))
            w.sets[set_id] = tuple(sorted(members))

    async def _copies(src: Any, turn: sync.TurnResult, **_: Any) -> dict[str, dict[str, str]]:
        turn.copies = list(w.copies)
        return {c["file_id"]: c for c in w.copies}

    async def _require_current(src: Any) -> None:
        return None

    @contextlib.asynccontextmanager
    async def _lease(org: str, namespace: str, **_: Any) -> AsyncIterator[None]:
        yield

    async def _still(src: Any, row: store.PresenterRow) -> bool | None:
        return w.standing.get(row.person, True)

    async def _access(src: Any, person: str, connection_id: str, **_: Any) -> Any:
        return SimpleNamespace(person=person)

    async def _refresh(src: Any, copies: Any, list_of: Any, behind: Any = None) -> set[Any]:
        # Each copy brought to its list, one behind its item to what both lists admit.
        for c in copies:
            target = list_of(c)
            if behind is not None and behind(c):
                target = access_list.common(access_list.from_json(c["access_json"]), target)
            w.events.append(("list", (c["source_uri"], target)))
        return set()

    async def _sync_item(
        src: Any,
        f: Any,
        uri: str,
        prior: Any,
        run: Any,
        turn: Any,
        fetch_and_write: Any,
        *_: Any,
        **__: Any,
    ) -> bool:
        return await fetch_and_write() != "stop"

    async def _write_native(src: Any, doc: NativeDocument, **_: Any) -> str:
        w.events.append(("copy", (doc.source_uri, doc.access)))
        return "written"

    async def _retire(src: Any, listed: dict[str, str], gone: Any, run: Any, turn: Any) -> set[str]:
        w.retired_with.append(dict(listed))
        return set()

    @contextlib.contextmanager
    def _scope(org: str, cls: Any, *, credential_id: str, **_: Any) -> Iterator[Any]:
        w.draws.append(credential_id)
        drawing = SimpleNamespace(drawn=0)
        token = _DRAWING.set(drawing)
        try:
            yield drawing
        finally:
            _DRAWING.reset(token)

    monkeypatch.setattr(store, "source_rows", _source_rows)
    monkeypatch.setattr(store, "write", _write)
    monkeypatch.setattr(store, "write_listing", _write_listing)
    monkeypatch.setattr(store, "current_addresses", _current)
    monkeypatch.setattr(store, "dropped_addresses", _dropped)
    monkeypatch.setattr(store, "delete_superseded", _delete_superseded)
    monkeypatch.setattr(store, "tally", _tally)
    monkeypatch.setattr(store, "known_sets", _known)
    monkeypatch.setattr(store, "write_sets", _write_sets)
    monkeypatch.setattr(sync, "stored_copies_with_room", _copies)
    monkeypatch.setattr(sync, "require_current", _require_current)
    monkeypatch.setattr(sync, "sync_item", _sync_item)
    monkeypatch.setattr(sync, "retire_absent", _retire)
    monkeypatch.setattr(listing, "sources_lease", _lease)
    monkeypatch.setattr(presenters, "still_presents", _still)
    monkeypatch.setattr(connected_accounts, "presenter_access", _access)
    monkeypatch.setattr(mirror_turn, "refresh_lists", _refresh)
    monkeypatch.setattr(native_write, "write_native", _write_native)
    monkeypatch.setattr(upstream_draw, "scope", _scope)
    return w


def _pass(w: World) -> sync.TurnResult:
    result = sync.TurnResult()
    result.full = True
    started = time.monotonic()
    run = sync.Pass(budget=PassBudget(started, started + 600), left=1000)
    asyncio.run(listing.run_pass(WIKI, run, result))
    return result


def _set_of(*people: str) -> access_list.AccessList:
    return access_list.AccessList(presenters=observed.presenter_set_id(people))


def _copy(
    n: int, revision: datetime = EDITED, presenters: tuple[str, ...] = (A,)
) -> dict[str, str]:
    return {
        "file_id": f"{n:032x}",
        "source_uri": domain.mirror_uri(_page(n), SID),
        "source_revision": revision.isoformat(),
        "access_json": access_list.to_json(_set_of(*presenters)),
    }


def test_a_first_listing_runs_at_once_and_each_item_is_stored_once_with_its_set(
    world: World,
) -> None:
    world.rows = {A: _row(A), B: _row(B)}
    world.kind.opens = {
        A: [ListedItem(_page(1), EDITED), ListedItem(_page(2), EDITED)],
        B: [ListedItem(_page(2), EDITED)],
    }
    result = _pass(world)
    a, b = world.rows[A], world.rows[B]
    assert a.complete_pass and b.complete_pass and a.complete_pass != b.complete_pass
    assert (a.first_listing_state, b.first_listing_state) == ("complete", "complete")
    # Page 1 only A opens, and A did not opt in: held back. Page 2 is stored once, with
    # the set of both, interned before the copy names it, and fetched through one of them.
    both = observed.presenter_set_id([A, B])
    assert world.events == [
        ("set", both),
        ("copy", (domain.mirror_uri(_page(2), SID), _set_of(A, B))),
    ]
    assert world.sets[both] == (A, B)
    fetched = [(who, address) for who, what, address in world.kind.calls if what == "fetch"]
    assert fetched == [(fetched[0][0], _page(2))] and fetched[0][0] in (A, B)
    assert (a.readable_count, a.held_back_count) == (1, 1)
    assert (b.readable_count, b.held_back_count) == (1, 0)
    assert result.documents_seen == 2
    assert result.kind_state[listing.KIND_STATE]["listed"] == 2


def test_an_item_one_presenter_opens_is_stored_once_they_opt_in(world: World) -> None:
    world.rows = {A: _row(A, single_presenter_opt_in=True)}
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)]}
    world.kind.private = {}
    _pass(world)
    assert world.events[-1] == ("copy", (domain.mirror_uri(_page(1), SID), _set_of(A)))
    # One the kind reports private to one person is held back whoever else lists it.
    world.rows = {A: _row(A), B: _row(B)}
    world.kind.opens = {A: [ListedItem(_page(3), EDITED)], B: [ListedItem(_page(3), EDITED)]}
    world.kind.private = {_page(3): True}
    world.events = []
    _pass(world)
    assert world.events == []


def test_an_unchanged_copy_has_its_list_rewritten_only_when_its_set_changed(
    world: World,
) -> None:
    world.rows = {
        A: _complete(A, "old-a", timedelta(hours=1)),
        B: _complete(B, "old-b", timedelta(hours=1)),
    }
    world.copies = [_copy(1, presenters=(A,)), _copy(2, presenters=(A, B))]
    world.kind.opens = {
        A: [ListedItem(_page(1), EDITED), ListedItem(_page(2), EDITED)],
        B: [ListedItem(_page(1), EDITED), ListedItem(_page(2), EDITED)],
    }
    _pass(world)
    # Neither revision changed: no fetch, and each copy is brought to its set, which the
    # list rewrite compares with the one stored.
    assert [c for c in world.kind.calls if c[1] == "fetch"] == []
    lists = [e for e in world.events if e[0] == "list"]
    assert lists == [
        ("list", (domain.mirror_uri(_page(1), SID), _set_of(A, B))),
        ("list", (domain.mirror_uri(_page(2), SID), _set_of(A, B))),
    ]
    # Both copies are still listed: none is retired.
    assert world.retired_with == [{f"{1:032x}": lists[0][1][0], f"{2:032x}": lists[1][1][0]}]


def test_a_new_revision_is_fetched_through_the_presenter_who_listed_it_first(
    world: World,
) -> None:
    world.rows = {
        A: _complete(A, "old-a", timedelta(hours=1)),
        B: _complete(B, "old-b", timedelta(hours=1)),
    }
    world.copies = [_copy(1, presenters=(A, B))]
    later = EDITED + timedelta(days=1)
    world.kind.opens = {A: [ListedItem(_page(1), later)], B: [ListedItem(_page(1), later)]}
    _pass(world)
    fetches = [(who, address) for who, what, address in world.kind.calls if what == "fetch"]
    first = min(
        (r for r in world.listing if r.address == _page(1)), key=lambda r: r.listed_at
    ).presenter
    assert fetches == [(first, _page(1))]
    assert world.events[-1] == ("copy", (domain.mirror_uri(_page(1), SID), _set_of(A, B)))


def test_a_changed_revision_whose_fetch_is_given_up_keeps_no_presenter_who_lost_it(
    world: World,
) -> None:
    """C stops listing page 1 while A and B list a new revision of it, too large to
    store: the old copy stays, read by nobody, until a fetch writes the new set. A copy
    whose revision changed but whose set did not keeps its set."""
    world.rows = {
        p: _complete(p, f"old-{p[0]}", timedelta(hours=1), single_presenter_opt_in=True)
        for p in (A, B, C)
    }
    world.copies = [_copy(1, presenters=(A, B, C)), _copy(2, presenters=(A, B))]
    later = EDITED + timedelta(days=1)
    world.kind.opens = {
        A: [ListedItem(_page(1), later), ListedItem(_page(2), later)],
        B: [ListedItem(_page(1), later), ListedItem(_page(2), later)],
        C: [ListedItem(_page(3), EDITED)],
    }
    world.kind.fetch_raises = {
        _page(1): notion_client.TooLarge("too large"),
        _page(2): notion_client.TooLarge("too large"),
    }
    result = _pass(world)
    lists = dict(e[1] for e in world.events if e[0] == "list")
    assert lists[domain.mirror_uri(_page(1), SID)] == access_list.AccessList()
    assert not access_list.allows(
        lists[domain.mirror_uri(_page(1), SID)], subject=A, emails=frozenset({A})
    )
    assert lists[domain.mirror_uri(_page(2), SID)] == _set_of(A, B)
    assert [e for e in world.events if e[0] == "copy"] == [
        ("copy", (domain.mirror_uri(_page(3), SID), _set_of(C)))
    ]
    assert result.reasons == {"too_large": 2}


def test_a_presenter_who_left_is_stopped_and_their_account_sends_nothing(world: World) -> None:
    world.rows = {
        A: _complete(A, "old-a", timedelta(hours=1)),
        B: _complete(B, "old-b", timedelta(hours=1)),
    }
    world.listing = [
        dataclasses.replace(
            store.ListingRow(ORG, "support", SID, B, "old-b", _page(9), EDITED, EDITED)
        )
    ]
    world.standing = {B: False}
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)], B: [ListedItem(_page(9), EDITED)]}
    world.copies = [_copy(9, presenters=(B,))]
    _pass(world)
    assert world.rows[B].state == "stopped" and world.kind.requested(B) == []
    # B's last listing counts toward no set from this pass on: page 9 is retired.
    assert all(f"{9:032x}" not in listed for listed in world.retired_with)


def test_a_presenter_who_left_while_not_due_counts_toward_no_item_at_the_next_pass(
    world: World,
) -> None:
    """B was deactivated, or lost the collection, while their listing was not due: the
    pass reads their standing all the same, sets them stopped, sends nothing through their
    account, and retires the item only they listed. A failed read leaves a row as it is."""
    world.rows = {
        A: _complete(A, "old-a", timedelta(hours=1)),
        B: _complete(B, "old-b", timedelta(minutes=5), single_presenter_opt_in=True),
        C: _complete(C, "old-c", timedelta(minutes=5)),
    }
    world.listing = [
        store.ListingRow(ORG, "support", SID, B, "old-b", _page(9), EDITED, EDITED),
        store.ListingRow(ORG, "support", SID, C, "old-c", _page(9), EDITED, EDITED),
    ]
    world.copies = [_copy(9, presenters=(B, C))]
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)]}
    world.standing = {B: False, C: None}
    result = _pass(world)
    assert world.rows[B].state == "stopped" and world.kind.requested(B) == []
    assert world.rows[C].state == "presenting" and world.kind.requested(C) == []
    # Page 9 is now C's alone, and C did not opt in: held back, so retired.
    assert all(f"{9:032x}" not in listed for listed in world.retired_with)
    assert result.kind_state[listing.KIND_STATE]["stopped"] == 1


def test_a_failed_standing_read_skips_the_presenter_and_leaves_their_row(world: World) -> None:
    held = _complete(B, "old-b", timedelta(hours=1))
    world.rows = {A: _complete(A, "old-a", timedelta(hours=1)), B: held}
    world.standing = {B: None}
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)]}
    result = _pass(world)
    assert world.rows[B] == held and world.kind.requested(B) == []
    assert result.kind_state[listing.KIND_STATE]["skipped"] == 1


def test_a_failed_listing_keeps_the_last_complete_one(world: World) -> None:
    world.rows = {A: _complete(A, "old-a", timedelta(hours=1)), B: _row(B)}
    world.kind.failing = {A, B}
    _pass(world)
    a, b = world.rows[A], world.rows[B]
    assert (a.complete_pass, a.first_listing_state) == ("old-a", "complete")
    assert a.listing_failed_at is not None
    # A first listing that fails is shown as failed.
    assert (b.complete_pass, b.first_listing_state) == ("", "failed")
    assert b.listing_failed_at is not None


def test_a_listing_of_nothing_where_the_last_one_listed_items_is_a_failure(
    world: World,
) -> None:
    world.rows = {
        A: _complete(
            A, "old-a", timedelta(hours=1), readable_count=40, single_presenter_opt_in=True
        )
    }
    world.listing = [store.ListingRow(ORG, "support", SID, A, "old-a", _page(1), EDITED, EDITED)]
    world.copies = [_copy(1)]
    world.kind.opens = {A: []}
    _pass(world)
    assert world.rows[A].complete_pass == "old-a" and world.rows[A].listing_failed_at
    # The old listing still holds page 1: it is kept.
    assert world.retired_with == [{f"{1:032x}": domain.mirror_uri(_page(1), SID)}]


def test_once_nobody_presents_every_copy_is_retired(world: World) -> None:
    world.rows = {A: _complete(A, "old-a", timedelta(hours=1), state="stopped")}
    world.listing = [store.ListingRow(ORG, "support", SID, A, "old-a", _page(1), EDITED, EDITED)]
    world.copies = [_copy(1)]
    _pass(world)
    # A stopped presenter's listing is no current listing: nothing holds page 1.
    assert world.kind.calls == [] and world.retired_with == [{}]
    # A first listing that holds nothing leaves no current listing holding an item either.
    world.rows = {B: _row(B)}
    world.kind.opens = {B: []}
    world.retired_with = []
    _pass(world)
    assert world.rows[B].complete_pass and world.retired_with == [{}]


def test_a_stop_during_a_listing_reaches_the_pass_as_a_stop(world: World) -> None:
    """A stop is a BaseException; the pass sees it bare, as the supervisor catches it,
    never wrapped in an exception group, and writes and retires nothing after it."""
    world.rows = {A: _row(A), B: _row(B)}
    world.copies = [_copy(1)]
    listed = world.kind._items

    async def _items(person: str) -> AsyncIterator[ListedItem]:
        if person == B:
            raise pass_context.PassStopped()
        async for item in listed(person):
            yield item

    world.kind._items = _items  # type: ignore[method-assign]
    with pytest.raises(pass_context.PassStopped):
        _pass(world)
    assert world.rows[A].complete_pass == "" and world.retired_with == []


def test_without_the_offer_an_item_one_presenter_opens_is_held_back_despite_the_opt_in(
    world: World,
) -> None:
    world.rows = {A: _row(A, single_presenter_opt_in=True)}
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)]}
    off = dataclasses.replace(WIKI, kind_options={SINGLE_PRESENTER_OFFER.key: False})
    result = sync.TurnResult()
    result.full = True
    started = time.monotonic()
    run = sync.Pass(budget=PassBudget(started, started + 600), left=1000)
    asyncio.run(listing.run_pass(off, run, result))
    assert world.events == []
    assert (world.rows[A].readable_count, world.rows[A].held_back_count) == (0, 1)


def test_a_presenter_listed_by_the_store_but_not_read_by_the_pass_took_no_opt_in(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A person who presented since the pass read the rows can hold a current listing
    already (presenting again through the same connection keeps it): their item is held
    back, and the pass does not fail on the row it never read."""
    world.rows = {A: _complete(A, "old-a", timedelta(minutes=5), single_presenter_opt_in=True)}
    world.listing = [store.ListingRow(ORG, "support", SID, A, "old-a", _page(1), EDITED, EDITED)]
    read = store.source_rows

    async def _without_a(org: str, source_id: str, **kw: Any) -> list[store.PresenterRow]:
        return [r for r in await read(org, source_id, **kw) if r.person != A]

    monkeypatch.setattr(store, "source_rows", _without_a)
    _pass(world)
    assert world.events == [] and world.retired_with == [{}]


def test_a_dropped_item_stays_while_a_lookup_opens_it(world: World) -> None:
    """A kind whose listing is not a complete enumeration."""
    world.kind.complete_enumeration = False
    world.rows = {
        A: _complete(A, "old-a", timedelta(hours=1), readable_count=3, single_presenter_opt_in=True)
    }
    world.listing = [
        store.ListingRow(ORG, "support", SID, A, "old-a", _page(n), EDITED, EDITED)
        for n in (1, 2, 3)
    ]
    world.copies = [_copy(n) for n in (1, 2, 3)]
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)]}
    world.kind.lookups = {_page(2): True, _page(3): False}
    _pass(world)
    assert [c for c in world.kind.requested(A) if c[0] == "lookup"] == [
        ("lookup", _page(2)),
        ("lookup", _page(3)),
    ]
    current = world.rows[A].complete_pass
    assert sorted(r.address for r in world.listing if r.pass_id == current) == [
        _page(1),
        _page(2),
    ]
    [listed] = world.retired_with
    assert sorted(listed) == [f"{1:032x}", f"{2:032x}"]


def test_a_listing_s_requests_are_the_ones_its_scope_drew(world: World) -> None:
    """Fails when a listing's requests are estimated from the items it kept rather than
    counted as drawn, lookups included, or a failed listing counts one whatever it sent."""
    world.kind.complete_enumeration = False
    world.rows = {
        A: _complete(
            A, "old-a", timedelta(hours=1), readable_count=3, single_presenter_opt_in=True
        ),
        B: _complete(B, "old-b", timedelta(hours=1)),
    }
    world.listing = [
        store.ListingRow(ORG, "support", SID, A, "old-a", _page(n), EDITED, EDITED)
        for n in (1, 2, 3)
    ]
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)]}
    world.kind.lookups = {_page(2): True}
    world.kind.failing = {B}
    result = _pass(world)
    # A: one listing request and two lookups; B: the one request its failed listing sent.
    assert world.rows[A].listing_requests == 3
    assert world.rows[B].listing_requests == 0 and world.rows[B].listing_failed_at
    assert result.kind_state[listing.KIND_STATE]["requests"] == 4


def test_listings_no_presenter_row_names_are_deleted_once_the_pointers_move(
    world: World,
) -> None:
    """Fails when a replaced, failed or stopped person's listing outlives the pass that
    moved past it, or a current listing, or one this pass wrote, is deleted."""
    long_ago = EDITED - timedelta(days=1)
    world.rows = {
        A: _complete(A, "old-a", timedelta(hours=1)),
        B: _complete(B, "old-b", timedelta(minutes=5)),
        C: _complete(C, "old-c", timedelta(hours=1), state="stopped"),
    }
    world.listing = [
        store.ListingRow(ORG, "support", SID, A, "older-a", _page(1), EDITED, long_ago),
        store.ListingRow(ORG, "support", SID, A, "old-a", _page(1), EDITED, EDITED),
        store.ListingRow(ORG, "support", SID, B, "failed-b", _page(2), EDITED, long_ago),
        store.ListingRow(ORG, "support", SID, B, "old-b", _page(2), EDITED, EDITED),
        store.ListingRow(ORG, "support", SID, C, "old-c", _page(3), EDITED, EDITED),
    ]
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)]}
    _pass(world)
    [(before, kept)] = world.deletes
    # Deleted once A's pointer moved to the listing this pass wrote, which it keeps.
    assert kept == {A: world.rows[A].complete_pass, B: "old-b"}
    assert sorted({(r.presenter, r.pass_id) for r in world.listing}) == [
        (A, world.rows[A].complete_pass),
        (B, "old-b"),
    ]
    assert all(r.listed_at >= before for r in world.listing if r.presenter == A)


def test_an_observed_source_s_turn_is_its_listing_pass_in_the_mirror(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The sync pass dispatches an observed source to its listing pass, which runs in its
    namespace's mirror: its copies, sets and state are the mirror's. With auth off no
    pass syncs it."""
    from server.knowledge.app import mirrors

    unhomed = dataclasses.replace(WIKI, mirror="")
    seen: list[str] = []

    async def _ensure(org: str, namespace: str, **_: Any) -> str:
        return MIRROR

    async def _state(src: Any, mirror: str) -> dict[str, str]:
        return {"detail": "{}", "state_value": ""}

    @contextlib.asynccontextmanager
    async def _charged(*_: Any, **__: Any) -> AsyncIterator[None]:
        yield

    async def _run_pass(src: Any, run: Any, result: Any) -> None:
        seen.append(src.mirror)

    monkeypatch.setattr(mirrors, "ensure_mirror", _ensure)
    monkeypatch.setattr(sync, "mirror_state", _state)
    monkeypatch.setattr(mirror_turn, "charged_to_mirror", _charged)
    monkeypatch.setattr(listing, "run_pass", _run_pass)
    turn = sync._turn_of(unhomed)
    assert turn is listing.turn
    started = time.monotonic()
    run = sync.Pass(budget=PassBudget(started, started + 600), left=1000)
    result = asyncio.run(turn(unhomed, {}, run))
    assert seen == [MIRROR] and result.mirror == MIRROR and result.full
    monkeypatch.setattr(type(settings), "auth_actually_required", lambda self: True)
    assert sync._syncable(unhomed)
    monkeypatch.setattr(type(settings), "auth_actually_required", lambda self: False)
    assert not sync._syncable(unhomed)


def test_a_lookup_that_fails_fails_the_listing(world: World) -> None:
    world.kind.complete_enumeration = False
    world.kind.lookup_fails = True
    world.rows = {A: _complete(A, "old-a", timedelta(hours=1), readable_count=2)}
    world.listing = [
        store.ListingRow(ORG, "support", SID, A, "old-a", _page(n), EDITED, EDITED) for n in (1, 2)
    ]
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)]}
    _pass(world)
    assert world.rows[A].complete_pass == "old-a" and world.rows[A].listing_failed_at


def test_a_presenter_listed_within_the_cadence_is_not_listed_again(world: World) -> None:
    world.rows = {
        A: _complete(A, "old-a", timedelta(minutes=10)),
        B: _complete(B, "old-b", timedelta(minutes=40)),
    }
    _pass(world)
    assert world.kind.requested(A) == [] and world.kind.requested(B) == [("list", "")]
    assert world.rows[A].complete_pass == "old-a" and world.rows[B].complete_pass != "old-b"


def test_a_present_made_while_the_pass_ran_keeps_its_row(world: World) -> None:
    world.rows = {A: _row(A)}
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)]}
    # The person presents again through another account while their listing runs.
    again = _row(A, connection_id="conn-new", version=time.time_ns())
    world.meanwhile = {A: again}
    _pass(world)
    assert world.rows[A] == again


def test_waiting_presenters_are_admitted_in_order_while_the_rate_lists_them(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = _row(B, state="waiting", consented_at=datetime(2026, 12, 2, tzinfo=UTC))
    second = _row(C, state="waiting", consented_at=datetime(2026, 12, 3, tzinfo=UTC))
    world.rows = {A: _row(A), B: first, C: second}
    seen: list[dict[str, Any]] = []

    def _admitted(**kw: Any) -> int:
        seen.append(kw)
        return 1

    monkeypatch.setattr(observed, "admitted", _admitted)
    _pass(world)
    assert (world.rows[B].state, world.rows[C].state) == ("presenting", "waiting")
    assert seen[0]["presenting"] == 1 and seen[0]["waiting"] == 2
    # Admitted, B's first listing runs in the same pass.
    assert world.kind.requested(B) == [("list", "")] and world.kind.requested(C) == []


def test_a_presenter_s_requests_draw_on_their_own_connection(world: World) -> None:
    world.rows = {A: _row(A), B: _row(B)}
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)], B: [ListedItem(_page(1), EDITED)]}
    _pass(world)
    refs = {
        upstream_draw.credential_ref(connection_id=r.connection_id, source_id=SID)
        for r in world.rows.values()
    }
    assert set(world.draws) == refs and len(refs) == 2


# -- the cadence ----------------------------------------------------------------------


def test_the_cadence_is_the_stated_one_within_a_pass_s_interval_and_half_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "knowledge_source_acl_stale_seconds", 3600)
    monkeypatch.setattr(settings, "knowledge_source_sync_interval_seconds", 900)
    assert listing.cadence_of(WIKI) == 1800
    stated = dataclasses.replace(WIKI, kind_options={"listing_cadence_s": 86_400})
    assert listing.cadence_of(stated) == 1800
    monkeypatch.setattr(settings, "knowledge_source_sync_interval_seconds", 2400)
    assert listing.cadence_of(stated) == 2400


def test_a_cadence_the_source_cannot_meet_is_refused_naming_the_smallest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "knowledge_source_acl_stale_seconds", 3600)
    monkeypatch.setattr(settings, "knowledge_source_sync_interval_seconds", 900)
    assert listing.cadence_check(1800, presenters=10, requests=10, rate_rps=3) is None
    with pytest.raises(ValidationError) as above:
        listing.cadence_check(2400, presenters=0, requests=0, rate_rps=3)
    assert above.value.to_detail()["reason"] == "kind_options"
    with pytest.raises(ValidationError) as rate:
        listing.cadence_check(1800, presenters=2000, requests=100, rate_rps=3)
    detail = rate.value.to_detail()
    assert (detail["reason"], detail["binds"], detail["smallest_s"]) == (
        "cadence_unmeetable",
        "rate",
        16_680,
    )
    monkeypatch.setattr(settings, "knowledge_source_sync_interval_seconds", 1800)
    with pytest.raises(ValidationError) as turns:
        listing.cadence_check(1200, presenters=0, requests=0, rate_rps=3)
    assert (turns.value.to_detail()["binds"], turns.value.to_detail()["smallest_s"]) == (
        "turns",
        1800,
    )


def test_a_new_present_waits_behind_those_waiting_or_past_what_the_rate_lists(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _items(src: Any) -> int:
        return 10_000

    monkeypatch.setattr(listing, "_stored_items", _items)
    world.rows = {A: _row(A)}
    assert asyncio.run(listing.join_state(WIKI, C)) == observed.PresenterState.PRESENTING
    world.rows[B] = _row(B, state="waiting")
    assert asyncio.run(listing.join_state(WIKI, C)) == observed.PresenterState.WAITING
    # 108 presenters of 10,000 items fill a 1,800 s cadence at 3 a second, four at once.
    world.rows = {f"p{n}@example.com": _row(f"p{n}@example.com") for n in range(216)}
    world.reads = 0
    assert asyncio.run(listing.join_state(WIKI, C)) == observed.PresenterState.WAITING


def test_the_summary_counts_presenters_by_state_and_never_names_one(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def _items(src: Any) -> int:
        return 250

    monkeypatch.setattr(listing, "_stored_items", _items)
    world.rows = {
        A: _complete(A, "p", timedelta(minutes=5)),
        B: _complete(B, "p", timedelta(hours=2)),
        C: _row(C),
        "d@example.com": _row("d@example.com", state="waiting"),
        "e@example.com": _row("e@example.com", state="stopped", listing_requests=90),
    }
    found = asyncio.run(listing.summary(WIKI))
    assert dataclasses.asdict(found) == {
        "presenters": 3,
        "stale": 2,  # B past the bound, C with no complete listing yet
        "waiting": 1,
        "in_progress": 1,
        "cadence_s": 1800,
        "smallest_cadence_s": 900,
        # 250 stored items take 3 requests a listing; a stopped row's count is no listing.
        "listing_requests_per_day": 3 * 3 * 48,
    }
    # The requests a presenter's last listing sent, past what the stored items take.
    world.rows[A] = dataclasses.replace(world.rows[A], listing_requests=20)
    assert asyncio.run(listing.summary(WIKI)).listing_requests_per_day == 3 * 20 * 48


# -- the page store's scope -----------------------------------------------------------


def _scoped(items: list[dict[str, Any]], page: dict[str, Any]) -> bool:
    src = dataclasses.replace(WIKI, items=items)
    adapter = listing.adapter_for(src)
    return adapter.keep(page)


def test_the_page_store_listing_keeps_the_pages_the_source_reads() -> None:
    named = "11111111-1111-4111-8111-111111111111"
    under = {"id": "22222222-2222-4222-8222-222222222222", "parent": {"page_id": named}}
    elsewhere = {"id": "33333333-3333-4333-8333-333333333333", "parent": {"workspace": True}}
    assert _scoped([{"type": "workspace"}], elsewhere)
    assert _scoped([{"type": "page", "id": named}], {"id": named})
    assert _scoped([{"type": "page", "id": named}], under)
    assert not _scoped([{"type": "page", "id": named}], elsewhere)
    assert not listing.adapter_for(WIKI).complete_enumeration
    with pytest.raises(ValueError, match="no listing adapter"):
        listing.adapter_for(dataclasses.replace(WIKI, kind="gdrive"))


# -- the gauges -----------------------------------------------------------------------


def test_the_pass_publishes_presenters_by_state_and_the_requests_once(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fails when a pass's requests are counted twice, a removed source stays in the
    gauges, or a gauge names a source or a person."""
    published: list[tuple[dict[Any, int], dict[str, float]]] = []
    counted: list[tuple[str, int]] = []
    monkeypatch.setattr(listing, "_recorded", {})
    monkeypatch.setattr(
        listing.metrics_gauges,
        "set_observed_presenters",
        lambda states, stale: published.append((dict(states), dict(stale))),
    )
    monkeypatch.setattr(
        listing.metrics,
        "record_observed_listing_requests",
        lambda kind, n: counted.append((kind, n)),
    )
    world.rows = {A: _row(A), B: _row(B, state="waiting")}
    monkeypatch.setattr(observed, "admitted", lambda **_: 0)
    world.kind.opens = {A: [ListedItem(_page(1), EDITED)]}
    _pass(world)
    listing.publish([WIKI])
    listing.publish([WIKI])
    assert counted == [("notion", 1)]
    assert published[0] == (
        {("notion", "presenting"): 1, ("notion", "waiting"): 1},
        {"notion": 0.0},
    )
    listing.publish([])
    assert published[-1] == ({}, {})
