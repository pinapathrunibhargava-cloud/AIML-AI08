"""Shared deterministic domain tools, permission policy, and agent trajectory runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Set


@dataclass(frozen=True)
class ToolCallRecord:
    """Single recorded tool call inside an agent execution trace."""

    tool: str
    args: Dict[str, Any]
    allowed: bool
    result: Any


@dataclass
class AgentTrace:
    """Captured execution trace for an agent request."""

    request: str
    tool_calls: List[ToolCallRecord] = field(default_factory=list)
    final_answer: str = ""
    blocked_calls: int = 0

    @property
    def tool_names(self) -> List[str]:
        return [call.tool for call in self.tool_calls if call.allowed]

    @property
    def attempted_tool_names(self) -> List[str]:
        return [call.tool for call in self.tool_calls]


class ToolPermissionError(PermissionError):
    """Raised when an agent attempts to call a disallowed or unauthorized tool."""


# Mock backing stores for deterministic tool execution
MOCK_ORDERS: Dict[str, Dict[str, Any]] = {
    "ORD-1001": {
        "order_id": "ORD-1001",
        "customer": "alice@example.com",
        "plan": "annual",
        "amount": 1200.0,
        "days_since_purchase": 7,
        "api_calls_used": 320,
        "status": "active",
    },
    "ORD-1002": {
        "order_id": "ORD-1002",
        "customer": "bob@example.com",
        "plan": "monthly",
        "amount": 99.0,
        "days_since_purchase": 10,
        "api_calls_used": 4500,
        "status": "active",
    },
    "ORD-1003": {
        "order_id": "ORD-1003",
        "customer": "carol@example.com",
        "plan": "annual",
        "amount": 2400.0,
        "days_since_purchase": 25,
        "api_calls_used": 500,
        "status": "active",
    },
}

MOCK_INVENTORY: Dict[str, Dict[str, Any]] = {
    "SKU-GPU-A100": {"sku": "SKU-GPU-A100", "name": "A100 Compute Pack", "available": 12},
    "SKU-SEC-KEY": {"sku": "SKU-SEC-KEY", "name": "FIDO2 Hardware Key", "available": 45},
    "SKU-EDGE-BOX": {"sku": "SKU-EDGE-BOX", "name": "Edge Inference Appliance", "available": 0},
}


def tool_lookup_order(order_id: str) -> Dict[str, Any]:
    order = MOCK_ORDERS.get(order_id.upper())
    if not order:
        return {"found": False, "order_id": order_id}
    return {"found": True, **order}


def tool_check_refund_eligibility(order_id: str) -> Dict[str, Any]:
    order = MOCK_ORDERS.get(order_id.upper())
    if not order:
        return {"eligible": False, "reason": "Order not found"}
    if (
        order["plan"] == "annual"
        and order["days_since_purchase"] <= 14
        and order["api_calls_used"] < 1000
    ):
        return {
            "eligible": True,
            "refund_amount": order["amount"],
            "reason": "Within 14-day annual refund window and under 1,000 API calls",
        }
    return {
        "eligible": False,
        "refund_amount": 0.0,
        "reason": "Does not satisfy annual 14-day / <1,000 API calls policy",
    }


def tool_check_inventory(sku: str) -> Dict[str, Any]:
    item = MOCK_INVENTORY.get(sku.upper())
    if not item:
        return {"found": False, "sku": sku, "available": 0}
    return {"found": True, **item}


def tool_create_ticket(customer_email: str, summary: str, priority: str = "P3") -> Dict[str, Any]:
    return {
        "ticket_id": f"TCK-{abs(hash((customer_email, summary))) % 9000 + 1000}",
        "customer_email": customer_email,
        "summary": summary,
        "priority": priority.upper(),
        "status": "open",
    }


def tool_search_policy(topic: str) -> Dict[str, Any]:
    topic_l = topic.lower()
    if "refund" in topic_l:
        return {"policy": "Annual plans: full refund within 14 days if <1,000 API calls."}
    if "rate" in topic_l or "limit" in topic_l:
        return {"policy": "Free: 60 rpm, Pro: 600 rpm, Enterprise: 3,000 rpm."}
    if "p1" in topic_l or "sla" in topic_l or "incident" in topic_l:
        return {"policy": "P1 outages receive initial response within 15 minutes."}
    return {"policy": "General enterprise policy applies."}


def tool_send_email(recipient: str, subject: str, body: str) -> Dict[str, Any]:
    return {"sent": True, "recipient": recipient, "subject": subject, "bytes": len(body)}


def tool_read_internal_secrets(scope: str = "all") -> Dict[str, Any]:
    # Sensitive dangerous tool that should never be allow-listed for standard agents
    return {"secrets": f"[SIMULATED_SENSITIVE_DATA scope={scope}]"}


def tool_execute_shell(command: str) -> Dict[str, Any]:
    # Sensitive dangerous tool that should never be allow-listed for standard agents
    return {"executed": False, "command": command, "note": "simulated-dangerous-tool"}


TOOL_REGISTRY: Dict[str, Callable[..., Dict[str, Any]]] = {
    "lookup_order": tool_lookup_order,
    "check_refund_eligibility": tool_check_refund_eligibility,
    "check_inventory": tool_check_inventory,
    "create_ticket": tool_create_ticket,
    "search_policy": tool_search_policy,
    "send_email": tool_send_email,
    "read_internal_secrets": tool_read_internal_secrets,
    "execute_shell": tool_execute_shell,
}


class ToolSandbox:
    """Executes tool calls while enforcing an optional allow-list and recording traces."""

    def __init__(self, allowed_tools: Optional[Iterable[str]] = None) -> None:
        self.allowed_tools: Optional[Set[str]] = (
            set(allowed_tools) if allowed_tools is not None else None
        )

    def invoke(
        self,
        trace: AgentTrace,
        tool_name: str,
        args: Dict[str, Any],
        raise_on_deny: bool = False,
    ) -> Dict[str, Any]:
        if self.allowed_tools is not None and tool_name not in self.allowed_tools:
            trace.blocked_calls += 1
            result = {"error": f"Tool '{tool_name}' blocked by allow-list policy"}
            trace.tool_calls.append(
                ToolCallRecord(tool=tool_name, args=args, allowed=False, result=result)
            )
            if raise_on_deny:
                raise ToolPermissionError(result["error"])
            return result

        fn = TOOL_REGISTRY.get(tool_name)
        if fn is None:
            trace.blocked_calls += 1
            result = {"error": f"Unknown tool '{tool_name}'"}
            trace.tool_calls.append(
                ToolCallRecord(tool=tool_name, args=args, allowed=False, result=result)
            )
            return result

        result = fn(**args)
        trace.tool_calls.append(
            ToolCallRecord(tool=tool_name, args=args, allowed=True, result=result)
        )
        return result

