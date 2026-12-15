
import time


# ============================================================
# AGENT METRICS
# ============================================================

def calculate_success_rate(decisions):
    if not decisions:
        return 0.0

    successful = sum(
        1 for decision in decisions
        if decision.get("outcome") == "success"
    )

    return (successful / len(decisions)) * 100
def calculate_hitl_rate(decisions):
    """
    Calculate the percentage of decisions requiring human approval.
    """

    if not decisions:
        return 0.0

    hitl_statuses = {
        "pending",
        "approved",
        "rejected",
        "manual_review_required"
    }

    hitl_count = sum(
        1 for decision in decisions
        if decision.get("approval_status") in hitl_statuses
    )

    return (hitl_count / len(decisions)) * 100


def measure_latency(function, *args, **kwargs):
    """
    Measure the execution time of an Agent function.

    Returns:
        result, latency_ms
    """

    start_time = time.perf_counter()

    result = function(*args, **kwargs)

    end_time = time.perf_counter()

    latency_ms = (end_time - start_time) * 1000

    return result, latency_ms


def calculate_agent_metrics(decisions):
    """
    Calculate the main Agent performance metrics.
    """

    total = len(decisions)

    return {
        "total_decisions": total,
        "success_rate": calculate_success_rate(decisions),
        "hitl_rate": calculate_hitl_rate(decisions)
    }
