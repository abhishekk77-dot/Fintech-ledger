"""Deterministic Policy / Rules Engine evaluated ahead of ONNX ML (hybrid production risk architecture)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from fintech_engine.config import RulesConfig
from fintech_engine.fraud.velocity import VelocitySnapshot


@dataclass
class RuleEvaluation:
    # DECLINE | HOLD | APPROVE | PASS_TO_ML
    action: str
    rule_version: str
    triggered_rules: list[dict[str, Any]] = field(default_factory=list)


class RulesEngine:
    """Fast deterministic risk guardrails running in <0.05ms before ML scoring."""

    def __init__(self, config: RulesConfig | None = None) -> None:
        self.config = config or RulesConfig()
        self._blocklist = {x.lower() for x in self.config.blocklisted_owners}
        self._allowlist = {x.lower() for x in self.config.allowlisted_owners}

    def is_allowlisted(self, sender_owner: str) -> bool:
        return sender_owner.lower() in self._allowlist

    def evaluate(
        self,
        sender_owner: str,
        dest_owner: str,
        amount_minor: int,
        velocity: VelocitySnapshot,
    ) -> RuleEvaluation:
        triggered: list[dict[str, Any]] = []

        # 1. Sanctions / OFAC / blocklist instant DECLINE (always highest priority)
        if sender_owner.lower() in self._blocklist or dest_owner.lower() in self._blocklist:
            triggered.append(
                {
                    "rule_id": "OFAC_SANCTIONS_BLOCKLIST",
                    "action": "DECLINE",
                    "detail": f"Counterparty matched blocklist (sender={sender_owner}, dest={dest_owner})",
                }
            )
            return RuleEvaluation(action="DECLINE", rule_version=self.config.version, triggered_rules=triggered)

        # 2. Hard velocity ceiling (stops automated credential/card-testing bursts cold)
        if velocity.tx_count_1m >= self.config.hard_velocity_1m_limit:
            triggered.append(
                {
                    "rule_id": "HARD_VELOCITY_CEILING",
                    "action": "DECLINE",
                    "detail": f"tx_count_1m={velocity.tx_count_1m:.0f} >= limit {self.config.hard_velocity_1m_limit}",
                }
            )
            return RuleEvaluation(action="DECLINE", rule_version=self.config.version, triggered_rules=triggered)

        # 3. VIP allowlist bypass (audited)
        if self.is_allowlisted(sender_owner):
            triggered.append(
                {
                    "rule_id": "VIP_ALLOWLIST_BYPASS",
                    "action": "APPROVE",
                    "detail": f"Sender {sender_owner} is on allowlist",
                }
            )
            return RuleEvaluation(action="APPROVE", rule_version=self.config.version, triggered_rules=triggered)

        # 4. Mule-ring fan-in detector: many distinct senders funneling funds into one destination
        if velocity.dest_unique_senders_1h >= self.config.mule_ring_unique_senders_1h_limit:
            triggered.append(
                {
                    "rule_id": "MULE_RING_FAN_IN",
                    "action": "HOLD",
                    "detail": (
                        f"Destination received funds from {velocity.dest_unique_senders_1h:.0f} "
                        f"unique senders in 1h (>= {self.config.mule_ring_unique_senders_1h_limit})"
                    ),
                }
            )
            return RuleEvaluation(action="HOLD", rule_version=self.config.version, triggered_rules=triggered)

        _ = amount_minor
        return RuleEvaluation(action="PASS_TO_ML", rule_version=self.config.version, triggered_rules=triggered)
