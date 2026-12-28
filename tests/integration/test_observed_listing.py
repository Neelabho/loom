"""An observed source's listing tables through the store, against the ClickHouse at
LOOM_CH_HOST: the current listings read back grouped by address hold each presenting
person's `complete_pass` alone, as their latest row names it, for a source of ten
thousand presenters too, each address with its set's id; a new listing's dropped
addresses are those the last one held; a presenter set is known in the mirror that
interned it alone; and a pass deletes the listings no presenter row names.

A defect these fail on: an address read from a stopped or waiting person's listing, from
an older pass or an older version of a presenter row, or from another source; a read
that sends the presenters' pointers with the statement, which a large source outgrows;
a dropped address the new listing still holds; a set taken as interned in another
mirror; and a delete the replicated table refuses, or one that takes a listing a row
still names or one begun since the pass started. Skips without LOOM_CH_HOST.
"""

from __future__ import annotations

import dataclasses
import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

from server.knowledge.domain import observed
from server.knowledge.store import presenters
from tests.integration._eventually import wait_until
from tests.integration._in_process import run
from tests.integration._resources import unique_org

NS = "support"
ADA, BOB, CAT, DEE = "ada@example.com", "bob@example.com", "cat@example.com", "dee@example.com"


def _row(org: str, source_id: str, person: str, **over: Any) -> presenters.PresenterRow:
    row = presenters.presenter_row(
        org,
        NS,
        source_id,
        person,
        connection_id=f"conn-{person.split('@')[0]}",
        consented_at=datetime.now(UTC),
        notice_version=observed.NOTICE_VERSION,
        version=1,
    )
    return dataclasses.replace(row, first_listing_state="complete", **over)


def _listed(
    org: str, source_id: str, person: str, pass_id: str, address: str, minute: int = 0
) -> presenters.ListingRow:
    # Listed now: a row past the table's TTL could leave before the read.
    at = datetime.now(UTC).replace(microsecond=0) + timedelta(minutes=minute)
    return presenters.ListingRow(org, NS, source_id, person, pass_id, address, at, at)


def test_the_current_listings_hold_each_presenting_person_s_latest_pass_alone(
    ch_client: Any,
) -> None:
    org = unique_org("observed-current")
    wiki, other = (str(uuid.uuid4()) for _ in range(2))
    presenting = observed.PresenterState.PRESENTING.value
    rows = [
        # ada's older row named p0; her latest names p1
        _row(org, wiki, ADA, state=presenting, complete_pass="p0"),
        _row(org, wiki, ADA, state=presenting, complete_pass="p1", version=2),
        _row(org, wiki, BOB, state=presenting, complete_pass="p2"),
        _row(org, wiki, CAT, state=observed.PresenterState.STOPPED.value, complete_pass="p3"),
        _row(org, wiki, DEE, state=observed.PresenterState.WAITING.value, complete_pass="p4"),
    ]
    listing = [
        _listed(org, wiki, BOB, "p2", "https://example.com/a", minute=1),
        _listed(org, wiki, ADA, "p1", "https://example.com/a", minute=5),
        _listed(org, wiki, ADA, "p1", "https://example.com/b", minute=2),
        _listed(org, wiki, ADA, "p0", "https://example.com/c"),
        _listed(org, wiki, CAT, "p3", "https://example.com/c"),
        _listed(org, wiki, DEE, "p4", "https://example.com/c"),
        _listed(org, other, ADA, "p1", "https://example.com/d"),
    ]

    async def scenario() -> list[observed.ListedAddress]:
        await presenters.write(rows)
        await presenters.write_listing(listing)
        return await presenters.current_addresses(org, wiki)

    found = run(scenario)
    assert [(f.address, f.presenters, f.first) for f in found] == [
        ("https://example.com/a", (ADA, BOB), BOB),
        ("https://example.com/b", (ADA,), ADA),
    ]
    assert found[0].edited_at == listing[1].edited_at
    assert [f.set_id for f in found] == [
        observed.presenter_set_id([ADA, BOB]),
        observed.presenter_set_id([ADA]),
    ]


def test_one_item_ten_thousand_presenters_list_reads_back_as_one_address(
    ch_client: Any,
) -> None:
    org = unique_org("observed-wide")
    wiki = str(uuid.uuid4())
    people = [f"person-{n:05d}@example.com" for n in range(10_000)]
    presenting = observed.PresenterState.PRESENTING.value

    async def scenario() -> list[observed.ListedAddress]:
        await presenters.write(
            [_row(org, wiki, p, state=presenting, complete_pass=f"pass-{p}") for p in people]
        )
        await presenters.write_listing(
            [_listed(org, wiki, p, f"pass-{p}", "https://example.com/shared") for p in people]
        )
        return await presenters.current_addresses(org, wiki)

    [found] = run(scenario)
    assert found.address == "https://example.com/shared"
    assert found.presenters == tuple(people)


def test_a_new_listing_s_dropped_addresses_are_those_the_last_one_held(
    ch_client: Any,
) -> None:
    org = unique_org("observed-dropped")
    wiki = str(uuid.uuid4())
    listing = [
        *(_listed(org, wiki, ADA, "p1", f"https://example.com/{a}") for a in "abc"),
        _listed(org, wiki, ADA, "p2", "https://example.com/b"),
        _listed(org, wiki, BOB, "p1", "https://example.com/z"),
    ]

    async def scenario() -> tuple[list[str], list[str]]:
        await presenters.write_listing(listing)
        everything = await presenters.dropped_addresses(
            org, wiki, ADA, before="p1", now="p2", limit=10
        )
        after = await presenters.dropped_addresses(
            org, wiki, ADA, before="p1", now="p2", after=everything[0], limit=10
        )
        return everything, after

    everything, after = run(scenario)
    assert everything == ["https://example.com/a", "https://example.com/c"]
    assert after == ["https://example.com/c"]


def test_a_presenter_set_is_known_in_the_mirror_that_interned_it_alone(
    ch_client: Any,
) -> None:
    org = unique_org("observed-sets")
    mirror, elsewhere = (f"acl-{uuid.uuid4().hex[:24]}" for _ in range(2))
    ours, theirs = observed.presenter_set_id([ADA, BOB]), observed.presenter_set_id([CAT])

    async def scenario() -> tuple[set[str], set[str]]:
        await presenters.write_sets(org, mirror, {ours: [BOB, ADA]}, at=datetime.now(UTC))
        await presenters.write_sets(org, elsewhere, {theirs: [CAT]}, at=datetime.now(UTC))
        return (
            await presenters.known_sets(org, mirror, [ours, theirs]),
            await presenters.known_sets(org, elsewhere, [ours]),
        )

    assert run(scenario) == ({ours}, set())


def test_a_pass_deletes_the_listings_no_presenter_row_names(ch_client: Any) -> None:
    org = unique_org("observed-superseded")
    wiki, other = (str(uuid.uuid4()) for _ in range(2))
    presenting = observed.PresenterState.PRESENTING.value
    rows = [
        _row(org, wiki, ADA, state=presenting, complete_pass="p1"),
        _row(org, wiki, BOB, state=observed.PresenterState.WAITING.value, complete_pass="p2"),
        _row(org, wiki, CAT, state=observed.PresenterState.STOPPED.value, complete_pass="p3"),
    ]
    listing = [
        _listed(org, wiki, ADA, "p0", "https://example.com/a"),  # replaced by p1
        _listed(org, wiki, ADA, "p1", "https://example.com/a"),
        _listed(org, wiki, BOB, "p2", "https://example.com/b"),
        _listed(org, wiki, CAT, "p3", "https://example.com/c"),  # a stopped person's
        _listed(org, wiki, ADA, "p4", "https://example.com/a", minute=20),  # since the pass
        _listed(org, other, ADA, "p0", "https://example.com/a"),
    ]

    async def scenario() -> int:
        await presenters.write(rows)
        await presenters.write_listing(listing)
        before = datetime.now(UTC) + timedelta(minutes=10)
        return await presenters.delete_superseded(org, wiki, before=before)

    def left() -> list[tuple[str, str]]:
        found = ch_client.query(
            f"SELECT source_id, pass_id FROM {presenters.LISTING_TABLE} "
            "WHERE org = {org:String} ORDER BY source_id = {id:String}, pass_id",
            parameters={"org": org, "id": wiki},
        )
        return [("wiki" if sid == wiki else "other", pass_id) for sid, pass_id in found.result_rows]

    kept = [("other", "p0"), ("wiki", "p1"), ("wiki", "p2"), ("wiki", "p4")]
    assert run(scenario) == 2
    wait_until(lambda: left() == kept, description="the superseded listings deleted")
