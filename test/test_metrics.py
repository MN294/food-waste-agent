
from food_waste_agent.metrics import (
    calculate_success_rate,
    calculate_hitl_rate,
    calculate_agent_metrics,
    measure_latency
)


def sample_function():
    return "Agent completed successfully"


def test_metrics():

    decisions = [
        {
            "outcome": "success",
            "approval_status": "approved"
        },
        {
            "outcome": "success",
            "approval_status": "not_required"
        },
        {
            "outcome": "failed",
            "approval_status": "rejected"
        },
        {
            "outcome": "pending",
            "approval_status": "pending"
        }
    ]

    assert calculate_success_rate(decisions) == 50.0

    assert calculate_hitl_rate(decisions) == 75.0

    metrics = calculate_agent_metrics(decisions)

    assert metrics["total_decisions"] == 4

    result, latency = measure_latency(sample_function)

    assert result == "Agent completed successfully"
    assert latency >= 0

    print("Success Rate: 50%")
    print("HITL Rate: 75%")
    print(f"Latency: {latency:.4f} ms")
    print("Agent Metrics: PASSED")


if __name__ == "__main__":
    test_metrics()
