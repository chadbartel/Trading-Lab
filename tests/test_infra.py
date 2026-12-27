"""Offline AWS CDK v2 Template and ASL Step Functions definition assertions."""

from __future__ import annotations

import json
from typing import Any

from aws_cdk.assertions import Match, Template


def test_state_machine_is_standard_with_error_logging_and_two_week_retention(
    trading_pipeline_template: Template,
) -> None:
    trading_pipeline_template.resource_count_is("AWS::StepFunctions::StateMachine", 1)
    trading_pipeline_template.has_resource_properties(
        "AWS::StepFunctions::StateMachine",
        {
            "StateMachineName": "trading-lab-pipeline",
            "StateMachineType": "STANDARD",
            "LoggingConfiguration": {
                "Level": "ERROR",
                "IncludeExecutionData": False,
                "Destinations": [
                    {
                        "CloudWatchLogsLogGroup": {
                            "LogGroupArn": Match.object_like({"Fn::GetAtt": Match.any_value()})
                        }
                    }
                ],
            },
        },
    )

    trading_pipeline_template.has_resource_properties(
        "AWS::Logs::LogGroup",
        {
            "LogGroupName": "/aws/vendedlogs/states/trading-lab-pipeline",
            "RetentionInDays": 14,
        },
    )


def test_asl_definition_wires_choices_wait_retries_catch_and_native_sns_alert(
    trading_pipeline_asl_definition: dict[str, Any],
) -> None:
    asl = trading_pipeline_asl_definition
    assert asl["StartAt"] == "CheckMarketClock"
    assert asl["TimeoutSeconds"] == 900

    states = asl["States"]
    expected_states = {
        "CheckMarketClock",
        "IsMarketOpen",
        "MarketClosed",
        "WaitForVolatilitySettle",
        "EvaluateSignals",
        "RunRiskGate",
        "HasApprovedOrders",
        "NoTradesExecuted",
        "ExecuteOrders",
        "NotifyFailure",
        "WorkflowFailed",
    }
    assert expected_states.issubset(states.keys())

    # Choice 1: IsMarketOpen
    is_market_open = states["IsMarketOpen"]
    assert is_market_open["Type"] == "Choice"
    assert is_market_open["Default"] == "EvaluateSignals"
    choices = is_market_open["Choices"]
    assert any(
        c.get("Variable") == "$.market_open"
        and c.get("BooleanEquals") is False
        and c.get("Next") == "MarketClosed"
        for c in choices
    )
    assert any(
        c.get("Next") == "WaitForVolatilitySettle"
        and isinstance(c.get("And"), list)
        and any(
            cond.get("Variable") == "$.wait_seconds"
            and cond.get("NumericGreaterThan") == 0
            for cond in c["And"]
        )
        for c in choices
    )
    assert states["MarketClosed"]["Type"] == "Succeed"

    # Wait state uses SecondsPath: $.wait_seconds
    wait_state = states["WaitForVolatilitySettle"]
    assert wait_state["Type"] == "Wait"
    assert wait_state["SecondsPath"] == "$.wait_seconds"
    assert wait_state["Next"] == "EvaluateSignals"

    # Choice 2: HasApprovedOrders
    has_orders = states["HasApprovedOrders"]
    assert has_orders["Type"] == "Choice"
    assert has_orders["Default"] == "NoTradesExecuted"
    assert has_orders["Choices"] == [
        {
            "Variable": "$.approved_orders[0]",
            "IsPresent": True,
            "Next": "ExecuteOrders",
        }
    ]
    assert states["NoTradesExecuted"]["Type"] == "Succeed"

    # Unified Retry + Catch on every Lambda Task state
    for task_name in ("CheckMarketClock", "EvaluateSignals", "RunRiskGate", "ExecuteOrders"):
        task = states[task_name]
        assert task["Type"] == "Task"
        retries = task["Retry"]
        assert len(retries) == 1
        assert set(retries[0]["ErrorEquals"]) == {
            "States.Timeout",
            "Lambda.ServiceException",
            "Lambda.TooManyRequestsException",
            "RetryableNetworkError",
        }
        assert retries[0]["BackoffRate"] == 2
        assert retries[0]["MaxAttempts"] == 3
        assert retries[0]["JitterStrategy"] == "FULL"

        catches = task["Catch"]
        assert catches == [
            {
                "ErrorEquals": ["States.ALL"],
                "ResultPath": "$.error_info",
                "Next": "NotifyFailure",
            }
        ]

    # Native SNS Publish failure notification (no extra Lambda)
    notify = states["NotifyFailure"]
    assert notify["Type"] == "Task"
    assert notify["Resource"].endswith(":states:::sns:publish")
    assert notify["Next"] == "WorkflowFailed"

    params = notify["Parameters"]
    msg_attrs = params["MessageAttributes"]
    assert msg_attrs["event_type"] == {
        "DataType": "String",
        "StringValue": "notification.email.requested",
    }
    assert msg_attrs["source"] == {
        "DataType": "String",
        "StringValue": "trading-lab",
    }
    assert msg_attrs["schema_version"] == {
        "DataType": "String",
        "StringValue": "1.0",
    }

    msg = params["Message"]
    assert msg["source"] == "trading-lab"
    assert msg["event_type"] == "notification.email.requested"
    assert msg["schema_version"] == "1.0"
    assert msg["data"]["body_format"] == "text"
    assert "subject.$" in msg["data"]
    assert "body.$" in msg["data"]

    assert states["WorkflowFailed"]["Type"] == "Fail"


def test_eventbridge_scheduler_targets_state_machine_with_new_york_timezone(
    trading_pipeline_template: Template,
) -> None:
    trading_pipeline_template.resource_count_is("AWS::Scheduler::Schedule", 1)
    trading_pipeline_template.has_resource_properties(
        "AWS::Scheduler::Schedule",
        {
            "Name": "trading-lab-market-schedule",
            "ScheduleExpression": "cron(0,30 9-15 ? * MON-FRI *)",
            "ScheduleExpressionTimezone": "America/New_York",
            "State": "ENABLED",
            "FlexibleTimeWindow": {"Mode": "OFF"},
            "Target": Match.object_like(
                {
                    "Arn": Match.object_like({"Ref": Match.any_value()}),
                    "RoleArn": Match.object_like({"Fn::GetAtt": Match.any_value()}),
                }
            ),
        },
    )

    # Scheduler execution role strictly scoped to states:StartExecution on state machine ARN
    policies = trading_pipeline_template.find_resources("AWS::IAM::Policy")
    scheduler_policy = next(
        policy
        for logical_id, policy in policies.items()
        if "MarketScheduleExecutionRole" in logical_id
    )
    statements = scheduler_policy["Properties"]["PolicyDocument"]["Statement"]
    assert len(statements) == 1
    assert statements[0]["Action"] == "states:StartExecution"
    assert statements[0]["Effect"] == "Allow"
    assert "Ref" in statements[0]["Resource"]


def test_stage_lambdas_enforce_python314_arm64_log_retention_and_least_privilege_split(
    trading_pipeline_template: Template,
) -> None:
    functions = trading_pipeline_template.find_resources("AWS::Lambda::Function")
    assert len(functions) == 4

    expected_stages = {
        "trading-lab-check-market-clock": (
            "trading_lab.handlers.check_market_clock.lambda_handler",
            256,
            30,
            "false",
        ),
        "trading-lab-evaluate-signals": (
            "trading_lab.handlers.evaluate_signals.lambda_handler",
            512,
            90,
            "false",
        ),
        "trading-lab-run-risk-gate": (
            "trading_lab.handlers.run_risk_gate.lambda_handler",
            256,
            30,
            "false",
        ),
        "trading-lab-execute-orders": (
            "trading_lab.handlers.execute_orders.lambda_handler",
            256,
            60,
            "true",
        ),
    }

    for fn_name, (handler, memory, timeout, exec_enabled) in expected_stages.items():
        trading_pipeline_template.has_resource_properties(
            "AWS::Lambda::Function",
            {
                "FunctionName": fn_name,
                "Handler": handler,
                "Runtime": "python3.14",
                "Architectures": ["arm64"],
                "MemorySize": memory,
                "Timeout": timeout,
                "ReservedConcurrentExecutions": 2,
                "VpcConfig": Match.absent(),
                "Layers": [Match.object_like({"Ref": Match.any_value()})],
                "Environment": {
                    "Variables": Match.object_like(
                        {
                            "PAPER_ONLY": "true",
                            "ORDER_EXECUTION_ENABLED": exec_enabled,
                        }
                    )
                },
            },
        )
        trading_pipeline_template.has_resource_properties(
            "AWS::Logs::LogGroup",
            {
                "LogGroupName": f"/aws/lambda/{fn_name}",
                "RetentionInDays": 14,
            },
        )

    # Verify ONLY ExecuteOrders gets /trading-lab/execution/* SSM parameter permissions
    policies = trading_pipeline_template.find_resources("AWS::IAM::Policy")
    execution_ssm_holders = [
        logical_id
        for logical_id, policy in policies.items()
        if ":parameter/trading-lab/execution/*"
        in json.dumps(policy["Properties"]["PolicyDocument"])
    ]
    assert len(execution_ssm_holders) == 1
    assert "ExecuteOrdersStage" in execution_ssm_holders[0]

    # Verify sns:Publish is granted ONLY to StateMachineExecutionRole and ExecuteOrdersStage
    sns_publish_holders = [
        logical_id
        for logical_id, policy in policies.items()
        if any(
            stmt.get("Action") == "sns:Publish"
            for stmt in policy["Properties"]["PolicyDocument"]["Statement"]
        )
    ]
    assert len(sns_publish_holders) == 2
    assert any("StateMachineExecutionRole" in lid for lid in sns_publish_holders)
    assert any("ExecuteOrdersStage" in lid for lid in sns_publish_holders)


def test_zero_cost_guardrails_permissions_boundary_and_bootstrap_qualifier(
    trading_pipeline_template: Template,
) -> None:
    template_json = trading_pipeline_template.to_json()

    # Zero paid networking, KMS CMK, Secrets Manager, Function URL, or Provisioned Concurrency
    trading_pipeline_template.resource_count_is("AWS::KMS::Key", 0)
    trading_pipeline_template.resource_count_is("AWS::EC2::VPC", 0)
    trading_pipeline_template.resource_count_is("AWS::EC2::NatGateway", 0)
    trading_pipeline_template.resource_count_is("AWS::SecretsManager::Secret", 0)
    trading_pipeline_template.resource_count_is("AWS::Lambda::Url", 0)
    trading_pipeline_template.resource_count_is("AWS::Lambda::Version", 0)
    trading_pipeline_template.resource_count_is("AWS::Lambda::Alias", 0)

    # Every IAM role (4 Lambdas + State Machine + Scheduler) attaches antigravity-cdk-boundary
    roles = trading_pipeline_template.find_resources("AWS::IAM::Role")
    assert len(roles) == 6
    for role in roles.values():
        boundary_str = json.dumps(role["Properties"].get("PermissionsBoundary", ""))
        assert "antigravity-cdk-boundary" in boundary_str

    # Offline-safe SSM parameter imports and agy01 bootstrap qualifier
    params = template_json.get("Parameters", {})
    ssm_defaults = {
        param["Default"]
        for param in params.values()
        if param.get("Type") == "AWS::SSM::Parameter::Value<String>"
    }
    assert "/shared/events/bus-topic-arn" in ssm_defaults
    assert "/shared/layers/pydantic-py314-arm64/arn" in ssm_defaults
    assert "/shared/services/state-store/url" in ssm_defaults
    assert "/shared/services/state-store/arn" in ssm_defaults
    assert params["BootstrapVersion"]["Default"] == "/cdk-bootstrap/agy01/version"


def test_google_drive_invoker_managed_policy_and_declarative_sheets_env(
    trading_pipeline_template: Template,
) -> None:
    template_json = trading_pipeline_template.to_json()
    serialized = json.dumps(template_json)

    # Zero hardcoded google-drive-service Lambda ARNs anywhere in template
    assert "/google-drive-service/lambda-arn" not in serialized
    assert "google-drive-service-handler" not in serialized

    # Strictly RunRiskGateStage and ExecuteOrdersStage attach google-drive-service-invoker
    roles = trading_pipeline_template.find_resources("AWS::IAM::Role")
    invoker_policy_holders = [
        logical_id
        for logical_id, role in roles.items()
        if "google-drive-service-invoker"
        in json.dumps(role["Properties"].get("ManagedPolicyArns", []))
    ]
    assert len(invoker_policy_holders) == 2
    assert any("RunRiskGateStage" in lid for lid in invoker_policy_holders)
    assert any("ExecuteOrdersStage" in lid for lid in invoker_policy_holders)

    # Declarative non-secret Google Sheets env vars configured on both logging Lambdas
    for fn_name in ("trading-lab-run-risk-gate", "trading-lab-execute-orders"):
        trading_pipeline_template.has_resource_properties(
            "AWS::Lambda::Function",
            {
                "FunctionName": fn_name,
                "Environment": {
                    "Variables": Match.object_like(
                        {
                            "GOOGLE_SHEETS_LOGGING_ENABLED": "true",
                            "GOOGLE_SHEETS_SERVICE_NAME": "trading-lab",
                            "GOOGLE_SHEETS_DOC_KEY": "trade-history",
                            "GOOGLE_SHEETS_TITLE": "Trading Lab - Trade & Decision History",
                            "GOOGLE_SHEETS_DECISIONS_TAB": "decisions_and_trades",
                        }
                    )
                },
            },
        )


def test_resolve_lambda_code_path_prefers_bundle_and_enforces_require_bundle(
    tmp_path: Any,
) -> None:
    import pytest

    from infra.constructs.stage_lambda import resolve_lambda_code_path

    src_dir = tmp_path / "src"
    (src_dir / "trading_lab").mkdir(parents=True)
    (src_dir / "trading_lab" / "__init__.py").write_text("", encoding="utf-8")

    # Offline fallback to src/ when build/lambda is absent
    assert (
        resolve_lambda_code_path(tmp_path, package_name="trading_lab", require_bundle=False)
        == src_dir
    )

    # Deploy guard rejects missing bundle when REQUIRE_LAMBDA_BUNDLE=true
    with pytest.raises(ValueError, match="Lambda bundle not found"):
        resolve_lambda_code_path(tmp_path, package_name="trading_lab", require_bundle=True)

    # Prefers build/lambda once ./scripts/bundle_lambda.sh has staged the package
    bundle_dir = tmp_path / "build" / "lambda"
    (bundle_dir / "trading_lab").mkdir(parents=True)
    (bundle_dir / "trading_lab" / "__init__.py").write_text("", encoding="utf-8")
    assert (
        resolve_lambda_code_path(tmp_path, package_name="trading_lab", require_bundle=True)
        == bundle_dir
    )


def test_dockerfile_matches_python_314_requirement() -> None:
    """Ensure homelab Docker builds via Homelab-Ansible stay compatible with pyproject.toml."""
    from pathlib import Path

    dockerfile = (Path(__file__).resolve().parents[1] / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.14-slim" in dockerfile
