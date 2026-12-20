import time

from food_waste_agent.agent_tools import evaluate_inventory

from food_waste_agent.memory import (
    save_decision,
    update_approval,
    get_previous_decisions,
)

from food_waste_agent.approval import process_approval

from food_waste_agent.metrics import calculate_agent_metrics

from food_waste_agent.action_executor import execute_approved_action


def run_agent(
    forecast_df,
    inventory_df,
    approval_responses=None,
    policy_config=None,
    db_path="data/agent_memory.db",
    action_handlers=None,
):
    """
    Run the Food Waste Reduction Agent workflow.

    Steps:
    1. Evaluate inventory.
    2. Save recommendations in SQLite.
    3. Process human approval.
    4. Execute approved actions when handlers are available.
    5. Record execution outcomes.
    6. Calculate agent metrics.

    action_handlers:
        Optional dictionary mapping action names to functions.

    Example:
        {
            "markdown": markdown_handler,
            "donate": donation_handler
        }

    Note:
        If action_handlers is not provided,
        approved actions remain awaiting execution.
    """

    start_time = time.perf_counter()

    if approval_responses is None:
        approval_responses = {}

    if action_handlers is None:
        action_handlers = {}

    # --------------------------------------------------------
    # STEP 1: Evaluate inventory
    # --------------------------------------------------------

    recommendations = evaluate_inventory(
        forecast_df=forecast_df, inventory_df=inventory_df, policy_config=policy_config
    )

    results = []

    # --------------------------------------------------------
    # STEP 2: Process recommendations
    # --------------------------------------------------------

    for row in recommendations.to_dict(orient="records"):

        store = int(row["store_nbr"])
        item = int(row["item_nbr"])

        action = row["recommended_action"]
        action = row["recommended_action"]
        reason = row["reason"]

        # Memory: consult past decisions for this store-item
        past = get_previous_decisions(
            store_nbr=store, item_nbr=item, limit=5, db_path=db_path
        )
        rejected = sum(
            1
            for d in past
            if d["recommended_action"] == action and d["approval_status"] == "rejected"
        )
        if rejected:
            reason += f" Note: this action was rejected {rejected} time(s) recently."
        # Save decision in SQLite
        decision_id = save_decision(
            store_nbr=store,
            item_nbr=item,
            predicted_sales=float(row["predicted_sales"]),
            stock_on_hand=float(row["stock_on_hand"]),
            recommended_action=action,
            reason=reason,
            db_path=db_path,
        )

        # Get human approval response
        approval_key = (store, item)
        approved = approval_responses.get(approval_key)

        # Process Human-in-the-Loop approval
        approval_result = process_approval(
            decision_id=decision_id, recommended_action=action, approved=approved
        )

        approval_status = approval_result["approval_status"]

        # Save approval status
        update_approval(
            decision_id=decision_id, approval_status=approval_status, db_path=db_path
        )

        execution_result = None

        # ----------------------------------------------------
        # STEP 3: Determine and execute action
        # ----------------------------------------------------

        if action == "no_action":

            execution_status = "not_needed"

        elif not approval_result["execution_allowed"]:

            execution_status = "blocked"

        elif action not in action_handlers:

            execution_status = "awaiting_action_executor"

        else:

            decision = {
                "decision_id": decision_id,
                "store_nbr": store,
                "item_nbr": item,
                "recommended_action": action,
                "approval_status": approval_status,
                "predicted_sales": float(row["predicted_sales"]),
                "stock_on_hand": float(row["stock_on_hand"]),
                "reason": row["reason"],
            }

            execution_result = execute_approved_action(
                decision=decision, action_handlers=action_handlers, db_path=db_path
            )

            execution_status = execution_result["status"]

        # ----------------------------------------------------
        # STEP 4: Store result
        # ----------------------------------------------------

        results.append(
            {
                "decision_id": decision_id,
                "store_nbr": store,
                "item_nbr": item,
                "recommended_action": action,
                "approval_status": approval_status,
                "execution_allowed": approval_result["execution_allowed"],
                "execution_status": execution_status,
                "execution_result": execution_result,
                "predicted_sales": float(row["predicted_sales"]),
                "stock_on_hand": float(row["stock_on_hand"]),
                "reason": reason,
            }
        )

    # --------------------------------------------------------
    # STEP 5: Retrieve all saved decisions
    # --------------------------------------------------------

    saved_decisions = get_previous_decisions(limit=None, db_path=db_path)

    # --------------------------------------------------------
    # STEP 6: Calculate metrics
    # --------------------------------------------------------
    run_ids = {r["decision_id"] for r in results}# Get the IDs of the decisions in the current run to avoid double-counting metrics from previous runs
    current = [d for d in saved_decisions if d["decision_id"] in run_ids]
    metrics = calculate_agent_metrics(current)


    end_time = time.perf_counter()

    latency_ms = (end_time - start_time) * 1000

    metrics["latency_ms"] = round(latency_ms, 3)

    # --------------------------------------------------------
    # STEP 7: Return response
    # --------------------------------------------------------

    return {"status": "completed", "recommendations": results, "metrics": metrics}


def process_agent_approvals(
    recommendations,
    approval_responses,
    action_handlers=None,
    db_path="data/agent_memory.db",
):
    """
    Process human approval for previously saved recommendations.

    recommendations: The recommendations returned by run_agent().
    approval_responses: Dictionary keyed by (store_nbr, item_nbr).
    """

    if action_handlers is None:
        action_handlers = {}

    results = []

    run_ids = {r["decision_id"] for r in recommendations}

    for row in recommendations:

        decision_id = row["decision_id"]
        store = int(row["store_nbr"])
        item = int(row["item_nbr"])
        action = row["recommended_action"]

        approved = approval_responses.get((store, item))

        approval_result = process_approval(
            decision_id=decision_id, recommended_action=action, approved=approved
        )

        approval_status = approval_result["approval_status"]

        update_approval(
            decision_id=decision_id, approval_status=approval_status, db_path=db_path
        )

        execution_result = None

        if action == "no_action":
            execution_status = "not_needed"

        elif not approval_result["execution_allowed"]:
            execution_status = "blocked"

        elif action not in action_handlers:
            execution_status = "awaiting_action_executor"

        else:
            decision = {
                "decision_id": decision_id,
                "store_nbr": store,
                "item_nbr": item,
                "recommended_action": action,
                "approval_status": approval_status,
                "predicted_sales": row["predicted_sales"],
                "stock_on_hand": row["stock_on_hand"],
                "reason": row["reason"],
            }

            execution_result = execute_approved_action(
                decision=decision, action_handlers=action_handlers, db_path=db_path
            )

            execution_status = execution_result["status"]

        results.append(
            {
                **row,
                "approval_status": approval_status,
                "execution_allowed": approval_result["execution_allowed"],
                "execution_status": execution_status,
                "execution_result": execution_result,
            }
        )

    saved_decisions = get_previous_decisions(limit=None, db_path=db_path)

    metrics = calculate_agent_metrics(saved_decisions)

    return {"status": "completed", "recommendations": results, "metrics": metrics}
