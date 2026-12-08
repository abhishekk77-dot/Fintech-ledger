"""API idempotency tests: retry replay, payload mismatch (422), active lock (409), and stale-lock takeover."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from fastapi.testclient import TestClient

from fintech_engine.api.app import create_app
from fintech_engine.api.schemas import TransferRequest
from fintech_engine.db.models import IdempotencyKey
from fintech_engine.db.session import session_scope
from fintech_engine.ledger.idempotency import compute_request_hash


def test_idempotent_replay_payload_mismatch_and_stale_lock_recovery(pg_config, pg_engine_and_factory) -> None:
    app = create_app(pg_config)
    client = TestClient(app)

    a = client.post("/v1/accounts", json={"owner_id": "idem_alice", "currency": "USD"}).json()
    b = client.post("/v1/accounts", json={"owner_id": "idem_bob", "currency": "USD"}).json()
    a_id = a["available_account"]["id"]
    b_id = b["available_account"]["id"]

    dep = client.post(
        "/v1/deposits",
        headers={"Idempotency-Key": "dep-idem-1"},
        json={"destination_account_id": a_id, "amount_minor": 200_000, "currency": "USD"},
    )
    assert dep.status_code == 201

    transfer_payload = {
        "source_account_id": a_id,
        "destination_account_id": b_id,
        "amount_minor": 4_000,
        "currency": "USD",
        "channel": "ach",
        "charge_fee": True,
        "description": "Idempotent transfer",
    }

    # 1. First request executes normally
    r1 = client.post("/v1/transfers", headers={"Idempotency-Key": "tx-key-1"}, json=transfer_payload)
    assert r1.status_code == 200
    assert r1.headers.get("Idempotent-Replayed") is None
    bal_after_first = client.get(f"/v1/accounts/{a_id}").json()["balance_minor"]
    assert bal_after_first == 196_000

    # 2. Retry with identical key & payload returns exact cached response & does NOT double-charge
    r2 = client.post("/v1/transfers", headers={"Idempotency-Key": "tx-key-1"}, json=transfer_payload)
    assert r2.status_code == 200
    assert r2.headers.get("Idempotent-Replayed") == "true"
    assert r2.json() == r1.json()
    assert client.get(f"/v1/accounts/{a_id}").json()["balance_minor"] == 196_000

    # 3. Reusing same key with modified amount -> 422 Unprocessable Entity
    bad_payload = {**transfer_payload, "amount_minor": 9_999}
    r3 = client.post("/v1/transfers", headers={"Idempotency-Key": "tx-key-1"}, json=bad_payload)
    assert r3.status_code == 422

    # 4. Active IN_PROGRESS lock -> 409 Conflict with Retry-After
    payload_active = TransferRequest(**{**transfer_payload, "amount_minor": 2_500}).model_dump(mode="json")
    with session_scope(app.state.session_factory) as s:
        s.add(
            IdempotencyKey(
                tenant_id="dev_anonymous",
                key="tx-key-active",
                request_hash=compute_request_hash(payload_active),
                status="IN_PROGRESS",
                recovery_point="STARTED",
                locked_until=datetime.now(UTC) + timedelta(seconds=20),
            )
        )
    r4 = client.post("/v1/transfers", headers={"Idempotency-Key": "tx-key-active"}, json=payload_active)
    assert r4.status_code == 409
    assert r4.headers.get("Retry-After") == "1"

    # 5. Stale/expired IN_PROGRESS lock (simulating crashed worker) -> reclaimed cleanly!
    payload_stale = TransferRequest(**{**transfer_payload, "amount_minor": 3_000}).model_dump(mode="json")
    with session_scope(app.state.session_factory) as s:
        s.add(
            IdempotencyKey(
                tenant_id="dev_anonymous",
                key="tx-key-stale",
                request_hash=compute_request_hash(payload_stale),
                status="IN_PROGRESS",
                recovery_point="STARTED",
                locked_until=datetime.now(UTC) - timedelta(seconds=10),
            )
        )
    r5 = client.post("/v1/transfers", headers={"Idempotency-Key": "tx-key-stale"}, json=payload_stale)
    assert r5.status_code == 200
    assert r5.json()["status"] in ("POSTED", "HELD", "DECLINED")

    # Reconciliation passes cleanly
    rec = client.get("/v1/reconcile").json()
    assert rec["passed"] is True
