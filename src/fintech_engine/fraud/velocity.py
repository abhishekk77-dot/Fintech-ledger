"""Idempotent real-time velocity & entity-graph fan-in store with in-flight burst reservation."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass

from fintech_engine.config import VelocityConfig

logger = logging.getLogger(__name__)

# Atomic multi-pod Redis Lua script: computes rolling velocity + destination fan-in AND reserves
# an in-flight slot in a single server-side transaction so N pods cannot race on velocity bursts.
REDIS_RESERVE_IN_FLIGHT_LUA = """
local committed_key = KEYS[1]
local inflight_key  = KEYS[2]
local dest_key      = KEYS[3]
local cp_key        = KEYS[4]

local now           = tonumber(ARGV[1])
local short_cutoff  = tonumber(ARGV[2])
local long_cutoff   = tonumber(ARGV[3])
local idem_key      = ARGV[4]
local amount_minor  = tonumber(ARGV[5])
local src_id        = ARGV[6]
local dst_id        = ARGV[7]

-- Prune stale entries
redis.call('ZREMRANGEBYSCORE', committed_key, '-inf', now - 86400)
redis.call('ZREMRANGEBYSCORE', inflight_key, '-inf', now - 60)
redis.call('ZREMRANGEBYSCORE', dest_key, '-inf', long_cutoff)

local function parse_member(m)
    local sep = string.find(m, ':')
    if not sep then return m, 0 end
    return string.sub(m, 1, sep - 1), tonumber(string.sub(m, sep + 1)) or 0
end

local seen = {}
local tx_1m = 0
local tx_1h = 0
local sum_1h = 0
local in_flight_amt = 0
local last_ts = -1

local committed = redis.call('ZRANGEBYSCORE', committed_key, long_cutoff, '+inf', 'WITHSCORES')
for i = 1, #committed, 2 do
    local k, amt = parse_member(committed[i])
    local ts = tonumber(committed[i + 1])
    if k ~= idem_key then
        seen[k] = {ts, amt}
    end
end

local inflight = redis.call('ZRANGEBYSCORE', inflight_key, now - 60, '+inf', 'WITHSCORES')
for i = 1, #inflight, 2 do
    local k, amt = parse_member(inflight[i])
    local ts = tonumber(inflight[i + 1])
    if k ~= idem_key then
        seen[k] = {ts, amt}
        in_flight_amt = in_flight_amt + amt
    end
end

for _, v in pairs(seen) do
    local ts, amt = v[1], v[2]
    if ts > last_ts then last_ts = ts end
    if ts >= long_cutoff then
        tx_1h = tx_1h + 1
        sum_1h = sum_1h + amt
        if ts >= short_cutoff then
            tx_1m = tx_1m + 1
        end
    end
end

-- Destination fan-in (unique senders in past hour)
local dest_rows = redis.call('ZRANGEBYSCORE', dest_key, long_cutoff, '+inf')
local senders = {}
local unique_senders = 0
for i = 1, #dest_rows do
    local m = dest_rows[i]
    local sep = string.find(m, ':')
    if sep then
        local k = string.sub(m, 1, sep - 1)
        local s = string.sub(m, sep + 1)
        if k ~= idem_key and not senders[s] then
            senders[s] = true
            unique_senders = unique_senders + 1
        end
    end
end

local is_new = redis.call('SISMEMBER', cp_key, dst_id) == 1 and 0 or 1

-- Atomically reserve in-flight slot + fan-in entry
redis.call('ZADD', inflight_key, now, idem_key .. ':' .. tostring(amount_minor))
redis.call('EXPIRE', inflight_key, 120)
redis.call('ZADD', dest_key, now, idem_key .. ':' .. src_id)
redis.call('EXPIRE', dest_key, 7200)

return {tx_1m, tx_1h, sum_1h, in_flight_amt, unique_senders, is_new, tostring(last_ts)}
"""


@dataclass
class VelocitySnapshot:
    tx_count_1m: float
    tx_count_1h: float
    tx_amount_sum_1h: float
    amt_to_avg_ratio: float
    is_new_counterparty: float
    seconds_since_last_tx: float
    dest_unique_senders_1h: float = 0.0
    in_flight_amount_minor: int = 0


class VelocityStore:
    """Computes sub-millisecond rolling velocity & fan-in mule-ring features.

    Key production properties:
    1. Idempotent across retries: events are keyed by `idempotency_key` so retries never double-count.
    2. Burst-safe: `reserve_in_flight` tracks concurrent in-progress transfers BEFORE commit so 10
       simultaneous attacker requests cannot all see `tx_count_1m == 0` or stale balances.
    3. Graph fan-in: tracks unique senders paying each destination in the last hour (mule collector signal).
    """

    def __init__(self, config: VelocityConfig | None = None) -> None:
        self.config = config or VelocityConfig()
        self._lock = threading.Lock()
        # Committed events: source_account_id -> {idempotency_key: (ts, amount_minor, dest_account_id)}
        self._events: dict[str, dict[str, tuple[float, int, str]]] = {}
        # Active in-flight reservations: source_account_id -> {idempotency_key: (ts, amount_minor, dest_account_id)}
        self._in_flight: dict[str, dict[str, tuple[float, int, str]]] = {}
        # Destination fan-in: dest_account_id -> {idempotency_key: (ts, source_account_id)}
        self._dest_inbound: dict[str, dict[str, tuple[float, str]]] = {}
        self._counterparties: dict[str, set[str]] = {}
        self._redis = None
        self._lua_reserve = None
        if self.config.redis_url:
            try:
                import redis

                client = redis.Redis.from_url(self.config.redis_url, decode_responses=True, socket_timeout=0.05)
                client.ping()
                self._redis = client
                self._lua_reserve = client.register_script(REDIS_RESERVE_IN_FLIGHT_LUA)
                logger.info("Connected VelocityStore to Redis (multi-pod Lua enabled) at %s", self.config.redis_url)
            except Exception as exc:
                logger.warning("Redis unavailable (%s); falling back to in-memory VelocityStore.", exc)
                self._redis = None

    def reserve_in_flight(
        self,
        source_account_id: str,
        destination_account_id: str,
        amount_minor: int,
        idempotency_key: str,
        now_ts: float | None = None,
    ) -> VelocitySnapshot:
        """Atomically read current velocity snapshot AND reserve an in-flight slot for this transfer.

        Uses atomic Redis Lua across multiple Kubernetes pods when Redis is available, with seamless
        chaos-resilient fallback to the thread-safe in-memory store.
        """
        now = float(now_ts if now_ts is not None else time.time())
        if self._lua_reserve is not None:
            try:
                res = self._lua_reserve(
                    keys=[
                        f"vel:tx:{source_account_id}",
                        f"vel:inflight:{source_account_id}",
                        f"vel:dest:{destination_account_id}",
                        f"vel:cp:{source_account_id}",
                    ],
                    args=[
                        now,
                        now - self.config.short_window_seconds,
                        now - self.config.long_window_seconds,
                        idempotency_key,
                        int(amount_minor),
                        source_account_id,
                        destination_account_id,
                    ],
                )
                tx_1m, tx_1h, sum_1h, in_flight_amt, uniq_senders, is_new = (
                    float(res[0]),
                    float(res[1]),
                    float(res[2]),
                    int(res[3]),
                    float(res[4]),
                    float(res[5]),
                )
                last_ts = float(res[6])
                avg_amt = float(sum_1h / tx_1h) if tx_1h > 0 else float(max(amount_minor, 1))
                secs_since = min(3600.0, max(0.0, now - last_ts)) if last_ts > 0 else 3600.0
                return VelocitySnapshot(
                    tx_count_1m=tx_1m,
                    tx_count_1h=tx_1h,
                    tx_amount_sum_1h=sum_1h,
                    amt_to_avg_ratio=float(amount_minor / max(avg_amt, 1.0)),
                    is_new_counterparty=is_new,
                    seconds_since_last_tx=secs_since,
                    dest_unique_senders_1h=uniq_senders,
                    in_flight_amount_minor=in_flight_amt,
                )
            except Exception as exc:
                logger.warning("Redis Lua reserve failed (%s); falling back to in-memory store.", exc)

        with self._lock:
            snap = self._compute_snapshot_locked(
                source_account_id=source_account_id,
                destination_account_id=destination_account_id,
                amount_minor=amount_minor,
                now=now,
                exclude_idempotency_key=idempotency_key,
            )
            self._in_flight.setdefault(source_account_id, {})[idempotency_key] = (
                now,
                int(amount_minor),
                destination_account_id,
            )
            self._dest_inbound.setdefault(destination_account_id, {})[idempotency_key] = (
                now,
                source_account_id,
            )
            return snap

    def release_in_flight(
        self,
        source_account_id: str,
        destination_account_id: str,
        idempotency_key: str,
        committed: bool = False,
    ) -> None:
        """Release in-flight slot (and remove dest fan-in entry if transfer did not commit)."""
        with self._lock:
            if source_account_id in self._in_flight:
                self._in_flight[source_account_id].pop(idempotency_key, None)
            if not committed and destination_account_id in self._dest_inbound:
                self._dest_inbound[destination_account_id].pop(idempotency_key, None)

    def get_snapshot(
        self,
        source_account_id: str,
        destination_account_id: str,
        amount_minor: int,
        now_ts: float | None = None,
        exclude_idempotency_key: str | None = None,
    ) -> VelocitySnapshot:
        """Read-only velocity + fan-in snapshot including active in-flight reservations."""
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            return self._compute_snapshot_locked(
                source_account_id=source_account_id,
                destination_account_id=destination_account_id,
                amount_minor=amount_minor,
                now=now,
                exclude_idempotency_key=exclude_idempotency_key,
            )

    def _compute_snapshot_locked(
        self,
        source_account_id: str,
        destination_account_id: str,
        amount_minor: int,
        now: float,
        exclude_idempotency_key: str | None,
    ) -> VelocitySnapshot:
        short_cutoff = now - self.config.short_window_seconds
        long_cutoff = now - self.config.long_window_seconds
        prune_cutoff = now - 86_400.0
        inflight_ttl_cutoff = now - 60.0  # Auto-expire abandoned in-flight slots after 60s

        # Prune stale committed & in-flight events
        committed = self._events.get(source_account_id, {})
        for k in [k for k, (ts, _, _) in committed.items() if ts < prune_cutoff]:
            del committed[k]

        inflight = self._in_flight.get(source_account_id, {})
        for k in [k for k, (ts, _, _) in inflight.items() if ts < inflight_ttl_cutoff]:
            del inflight[k]

        # Merge committed + active in-flight keyed by idempotency_key (zero double-counting!)
        merged: dict[str, tuple[float, int, str]] = {**committed, **inflight}
        in_flight_amt = sum(
            amt
            for k, (_, amt, _) in inflight.items()
            if not (exclude_idempotency_key and k == exclude_idempotency_key)
        )

        tx_1m = 0
        tx_1h = 0
        sum_1h = 0
        all_amounts: list[int] = []
        last_ts: float | None = None

        for k, (ts, amt, _) in merged.items():
            if exclude_idempotency_key and k == exclude_idempotency_key:
                continue
            all_amounts.append(amt)
            if last_ts is None or ts > last_ts:
                last_ts = ts
            if ts >= long_cutoff:
                tx_1h += 1
                sum_1h += amt
                if ts >= short_cutoff:
                    tx_1m += 1

        avg_amt = float(sum(all_amounts) / len(all_amounts)) if all_amounts else float(max(amount_minor, 1))
        seen_dests = self._counterparties.get(source_account_id, set())
        is_new = 0.0 if destination_account_id in seen_dests else 1.0
        secs_since = min(3600.0, max(0.0, now - last_ts)) if last_ts is not None else 3600.0

        # Fan-in mule-ring collector metric: unique senders paying destination in past hour
        dest_ev = self._dest_inbound.get(destination_account_id, {})
        for k in [k for k, (ts, _) in dest_ev.items() if ts < long_cutoff]:
            del dest_ev[k]
        unique_senders = {
            src
            for k, (ts, src) in dest_ev.items()
            if ts >= long_cutoff and not (exclude_idempotency_key and k == exclude_idempotency_key)
        }

        return VelocitySnapshot(
            tx_count_1m=float(tx_1m),
            tx_count_1h=float(tx_1h),
            tx_amount_sum_1h=float(sum_1h),
            amt_to_avg_ratio=float(amount_minor / max(avg_amt, 1.0)),
            is_new_counterparty=is_new,
            seconds_since_last_tx=secs_since,
            dest_unique_senders_1h=float(len(unique_senders)),
            in_flight_amount_minor=int(in_flight_amt),
        )

    def record_event(
        self,
        source_account_id: str,
        destination_account_id: str,
        amount_minor: int,
        idempotency_key: str,
        now_ts: float | None = None,
    ) -> None:
        """Promote event to committed history keyed strictly by `idempotency_key` (idempotent on retry)."""
        now = float(now_ts if now_ts is not None else time.time())
        with self._lock:
            self._events.setdefault(source_account_id, {})[idempotency_key] = (
                now,
                int(amount_minor),
                destination_account_id,
            )
            if source_account_id in self._in_flight:
                self._in_flight[source_account_id].pop(idempotency_key, None)
            self._dest_inbound.setdefault(destination_account_id, {})[idempotency_key] = (
                now,
                source_account_id,
            )
            self._counterparties.setdefault(source_account_id, set()).add(destination_account_id)

        if self._redis is not None:
            try:
                zkey = f"vel:tx:{source_account_id}"
                member = f"{idempotency_key}:{int(amount_minor)}"
                pipe = self._redis.pipeline()
                pipe.zadd(zkey, {member: now})
                pipe.zremrangebyscore(zkey, "-inf", now - 86_400.0)
                pipe.expire(zkey, 90_000)
                pipe.execute()
            except Exception as exc:
                # Chaos-resilient: never fail checkout if Redis drops out mid-flight
                logger.warning("Redis record_event failed (%s); in-memory store retained event.", exc)

    def clear(self) -> None:
        with self._lock:
            self._events.clear()
            self._in_flight.clear()
            self._dest_inbound.clear()
            self._counterparties.clear()
