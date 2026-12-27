#!/usr/bin/env python3
"""AWS CDK v2 entrypoint for the zero-cost Trading-Lab Step Functions stack."""

from __future__ import annotations

import json
import os
from pathlib import Path

import aws_cdk as cdk
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_scheduler as scheduler
from aws_cdk import aws_sns as sns
from aws_cdk import aws_ssm as ssm
from constructs import Construct

from infra.constructs.stage_lambda import ZeroCostStageLambda, resolve_lambda_code_path
from infra.constructs.trading_workflow import TradingStepFunctionsWorkflow

DEFAULT_SHARED_SNS_TOPIC_ARN_SSM_PARAM = "/shared/events/bus-topic-arn"
DEFAULT_SHARED_PYDANTIC_LAYER_ARN_SSM_PARAM = "/shared/layers/pydantic-py314-arm64/arn"
DEFAULT_STATE_STORE_URL_SSM_PARAM = "/shared/services/state-store/url"
DEFAULT_STATE_STORE_ARN_SSM_PARAM = "/shared/services/state-store/arn"
DEFAULT_SCHEDULE_EXPRESSION = "cron(0,30 9-15 ? * MON-FRI *)"
DEFAULT_SCHEDULE_TIMEZONE = "America/New_York"
DEFAULT_WATCHLIST = "AAPL,MSFT,NVDA,AMZN,GOOGL,SPY"
DEFAULT_GOOGLE_DRIVE_INVOKER_POLICY_NAME = "google-drive-service-invoker"
DEFAULT_GOOGLE_SHEETS_DOC_KEY = "trade-history"
DEFAULT_GOOGLE_SHEETS_TITLE = "Trading Lab - Trade & Decision History"
DEFAULT_GOOGLE_SHEETS_DECISIONS_TAB = "decisions_and_trades"


def _parse_int(value: object, *, default: int) -> int:
    if value is None or str(value).strip() == "":
        return default
    return int(str(value).strip())


def _parse_bool(value: object, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    cleaned = str(value).strip().lower()
    if cleaned in {"yes", "true", "1"}:
        return True
    if cleaned in {"no", "false", "0"}:
        return False
    return default


class TradingPipelineStack(cdk.Stack):
    """Zero-cost stack deploying the Step Functions Standard trading pipeline and scheduler."""

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        service_name: str = "Trading Lab",
        service_slug: str = "trading-lab",
        package_name: str = "trading_lab",
        python_version: str = "3.14",
        shared_sns_topic_arn_ssm_param: str = DEFAULT_SHARED_SNS_TOPIC_ARN_SSM_PARAM,
        shared_pydantic_layer_arn_ssm_param: str = DEFAULT_SHARED_PYDANTIC_LAYER_ARN_SSM_PARAM,
        state_store_url_ssm_param: str = DEFAULT_STATE_STORE_URL_SSM_PARAM,
        state_store_arn_ssm_param: str = DEFAULT_STATE_STORE_ARN_SSM_PARAM,
        reserved_concurrency: int = 2,
        schedule_expression: str = DEFAULT_SCHEDULE_EXPRESSION,
        schedule_timezone: str = DEFAULT_SCHEDULE_TIMEZONE,
        post_open_wait_seconds: int = 0,
        ticker_allowlist: str = DEFAULT_WATCHLIST,
        benchmark_symbol: str = "SPY",
        enable_execution_summary_email: bool = False,
        require_lambda_bundle: bool = False,
        **kwargs: object,
    ) -> None:
        super().__init__(scope, construct_id, **kwargs)  # type: ignore[arg-type]

        if schedule_timezone != "America/New_York":
            raise ValueError(
                "schedule_timezone must be 'America/New_York' for EST/EDT US market alignment."
            )
        if post_open_wait_seconds < 0 or post_open_wait_seconds > 900:
            raise ValueError("post_open_wait_seconds must be between 0 and 900.")

        # Offline-safe CloudFormation dynamic SSM parameter references (never value_from_lookup).
        shared_bus_arn = ssm.StringParameter.value_for_string_parameter(
            self,
            shared_sns_topic_arn_ssm_param,
        )
        shared_event_bus = sns.Topic.from_topic_arn(
            self,
            "SharedEventBus",
            shared_bus_arn,
        )

        shared_layer_arn = ssm.StringParameter.value_for_string_parameter(
            self,
            shared_pydantic_layer_arn_ssm_param,
        )
        shared_pydantic_layer = lambda_.LayerVersion.from_layer_version_arn(
            self,
            "SharedPydanticLayer",
            shared_layer_arn,
        )

        state_store_url = ssm.StringParameter.value_for_string_parameter(
            self,
            state_store_url_ssm_param,
        )
        state_store_arn = ssm.StringParameter.value_for_string_parameter(
            self,
            state_store_arn_ssm_param,
        )

        project_root = Path(__file__).resolve().parents[1]
        code_path = resolve_lambda_code_path(
            project_root,
            package_name=package_name,
            require_bundle=require_lambda_bundle,
        )

        # Zero-drift provider-owned ManagedPolicy (no hardcoded google-drive-service Lambda ARN).
        google_drive_invoker_policy = iam.ManagedPolicy.from_managed_policy_name(
            self,
            "GoogleDriveInvokerPolicy",
            DEFAULT_GOOGLE_DRIVE_INVOKER_POLICY_NAME,
        )

        common_read_env = {
            "SERVICE_NAME": service_name,
            "SERVICE_SLUG": service_slug,
            "PAPER_ONLY": "true",
            "MARKET_TIMEZONE": schedule_timezone,
            "TICKER_ALLOWLIST": ticker_allowlist,
            "BENCHMARK_SYMBOL": benchmark_symbol,
            "ORDER_EXECUTION_ENABLED": "false",
        }
        google_sheets_env = {
            "GOOGLE_SHEETS_LOGGING_ENABLED": "true",
            "GOOGLE_SHEETS_SERVICE_NAME": service_slug,
            "GOOGLE_SHEETS_DOC_KEY": DEFAULT_GOOGLE_SHEETS_DOC_KEY,
            "GOOGLE_SHEETS_TITLE": DEFAULT_GOOGLE_SHEETS_TITLE,
            "GOOGLE_SHEETS_DECISIONS_TAB": DEFAULT_GOOGLE_SHEETS_DECISIONS_TAB,
        }

        # Stage 1: CheckMarketClock (30s, 256 MB, strictly read-only)
        self.check_market_clock_stage = ZeroCostStageLambda(
            self,
            "CheckMarketClockStage",
            function_name=f"{service_slug}-check-market-clock",
            handler=f"{package_name}.handlers.check_market_clock.lambda_handler",
            code_path=code_path,
            shared_layer=shared_pydantic_layer,
            python_version=python_version,
            memory_size=256,
            timeout_seconds=30,
            reserved_concurrency=reserved_concurrency,
            environment={
                **common_read_env,
                "REQUIRE_MARKET_OPEN": "true",
                "POST_OPEN_WAIT_SECONDS": str(post_open_wait_seconds),
                "CLOCK_SSM_PREFIX": f"/{service_slug}/clock",
                "ALPACA_PAPER_BASE_URL": "https://paper-api.alpaca.markets",
            },
        )
        clock_param_arn = self.format_arn(
            service="ssm",
            resource="parameter",
            resource_name=f"{service_slug}/clock/*",
        )
        self.check_market_clock_stage.function.add_to_role_policy(
            iam.PolicyStatement(
                sid="ReadMarketClockParameters",
                actions=["ssm:GetParameter"],
                resources=[clock_param_arn],
            )
        )
        self.check_market_clock_stage.function.add_to_role_policy(
            iam.PolicyStatement(
                sid="DecryptClockParametersViaSsm",
                actions=["kms:Decrypt"],
                resources=["*"],
                conditions={
                    "StringEquals": {
                        "kms:ViaService": f"ssm.{self.region}.amazonaws.com",
                    }
                },
            )
        )

        # Stage 2: EvaluateSignals (90s, 512 MB, strictly read-only)
        self.evaluate_signals_stage = ZeroCostStageLambda(
            self,
            "EvaluateSignalsStage",
            function_name=f"{service_slug}-evaluate-signals",
            handler=f"{package_name}.handlers.evaluate_signals.lambda_handler",
            code_path=code_path,
            shared_layer=shared_pydantic_layer,
            python_version=python_version,
            memory_size=512,
            timeout_seconds=90,
            reserved_concurrency=reserved_concurrency,
            environment={
                **common_read_env,
                "CONFIG_SSM_PREFIX": f"/{service_slug}/config",
                "LOOKBACK_BARS": "90",
                "ALLOW_SYNTHETIC_FALLBACK": "true",
            },
        )
        config_param_arn = self.format_arn(
            service="ssm",
            resource="parameter",
            resource_name=f"{service_slug}/config/*",
        )
        self.evaluate_signals_stage.function.add_to_role_policy(
            iam.PolicyStatement(
                sid="ReadSignalConfigParameters",
                actions=["ssm:GetParameter"],
                resources=[config_param_arn],
            )
        )

        # Stage 3: RunRiskGate (30s, 256 MB, read-only w.r.t. order placement)
        self.run_risk_gate_stage = ZeroCostStageLambda(
            self,
            "RunRiskGateStage",
            function_name=f"{service_slug}-run-risk-gate",
            handler=f"{package_name}.handlers.run_risk_gate.lambda_handler",
            code_path=code_path,
            shared_layer=shared_pydantic_layer,
            python_version=python_version,
            memory_size=256,
            timeout_seconds=30,
            reserved_concurrency=reserved_concurrency,
            environment={
                **common_read_env,
                **google_sheets_env,
                "CONFIG_SSM_PREFIX": f"/{service_slug}/config",
                "STATE_STORE_URL": state_store_url,
                "STATE_STORE_NAMESPACE": service_slug,
            },
        )
        if self.run_risk_gate_stage.function.role is not None:
            self.run_risk_gate_stage.function.role.add_managed_policy(
                google_drive_invoker_policy
            )
        self.run_risk_gate_stage.function.add_to_role_policy(
            iam.PolicyStatement(
                sid="ReadRiskConfigParameters",
                actions=["ssm:GetParameter"],
                resources=[config_param_arn],
            )
        )
        self.run_risk_gate_stage.function.add_to_role_policy(
            iam.PolicyStatement(
                sid="InvokeStateStoreForRiskChecks",
                actions=["lambda:InvokeFunctionUrl", "lambda:InvokeFunction"],
                resources=[state_store_arn],
            )
        )

        # Stage 4: ExecuteOrders (60s, 256 MB, SOLE stage permitted to submit orders)
        self.execute_orders_stage = ZeroCostStageLambda(
            self,
            "ExecuteOrdersStage",
            function_name=f"{service_slug}-execute-orders",
            handler=f"{package_name}.handlers.execute_orders.lambda_handler",
            code_path=code_path,
            shared_layer=shared_pydantic_layer,
            python_version=python_version,
            memory_size=256,
            timeout_seconds=60,
            reserved_concurrency=reserved_concurrency,
            environment={
                **common_read_env,
                **google_sheets_env,
                "ORDER_EXECUTION_ENABLED": "true",
                "EXECUTION_SSM_PREFIX": f"/{service_slug}/execution",
                "ALPACA_PAPER_BASE_URL": "https://paper-api.alpaca.markets",
                "STATE_STORE_URL": state_store_url,
                "STATE_STORE_NAMESPACE": service_slug,
                "SHARED_EVENTS_TOPIC_ARN": shared_bus_arn,
                "ENABLE_EXECUTION_SUMMARY_EMAIL": (
                    "true" if enable_execution_summary_email else "false"
                ),
            },
        )
        if self.execute_orders_stage.function.role is not None:
            self.execute_orders_stage.function.role.add_managed_policy(
                google_drive_invoker_policy
            )
        execution_param_arn = self.format_arn(
            service="ssm",
            resource="parameter",
            resource_name=f"{service_slug}/execution/*",
        )
        self.execute_orders_stage.function.add_to_role_policy(
            iam.PolicyStatement(
                sid="ReadExecutionBrokerParameters",
                actions=["ssm:GetParameter"],
                resources=[execution_param_arn],
            )
        )
        self.execute_orders_stage.function.add_to_role_policy(
            iam.PolicyStatement(
                sid="DecryptExecutionParametersViaSsm",
                actions=["kms:Decrypt"],
                resources=["*"],
                conditions={
                    "StringEquals": {
                        "kms:ViaService": f"ssm.{self.region}.amazonaws.com",
                    }
                },
            )
        )
        self.execute_orders_stage.function.add_to_role_policy(
            iam.PolicyStatement(
                sid="InvokeStateStoreForExecutionPersistence",
                actions=["lambda:InvokeFunctionUrl", "lambda:InvokeFunction"],
                resources=[state_store_arn],
            )
        )
        shared_event_bus.grant_publish(self.execute_orders_stage.function)

        # Standard Step Functions State Machine
        self.workflow = TradingStepFunctionsWorkflow(
            self,
            "TradingWorkflow",
            service_slug=service_slug,
            check_market_clock_fn=self.check_market_clock_stage.function,
            evaluate_signals_fn=self.evaluate_signals_stage.function,
            run_risk_gate_fn=self.run_risk_gate_stage.function,
            execute_orders_fn=self.execute_orders_stage.function,
            shared_event_bus=shared_event_bus,
            timeout_minutes=15,
        )

        # EventBridge Scheduler triggering Step Functions (states:StartExecution)
        self.scheduler_role = iam.Role(
            self,
            "MarketScheduleExecutionRole",
            assumed_by=iam.ServicePrincipal(
                "scheduler.amazonaws.com",
                conditions={"StringEquals": {"aws:SourceAccount": self.account}},
            ),
            description=(
                "Least-privilege execution role allowing EventBridge Scheduler to start "
                f"the {service_slug} Step Functions state machine."
            ),
        )
        self.scheduler_role.add_to_policy(
            iam.PolicyStatement(
                sid="StartTradingPipelineStateMachine",
                actions=["states:StartExecution"],
                resources=[self.workflow.state_machine.state_machine_arn],
            )
        )

        schedule_name = f"{service_slug}-market-schedule"
        self.market_schedule = scheduler.CfnSchedule(
            self,
            "MarketTradingSchedule",
            name=schedule_name,
            description=(
                "Weekday America/New_York trigger starting the Trading-Lab Step Functions workflow."
            ),
            schedule_expression=schedule_expression,
            schedule_expression_timezone=schedule_timezone,
            state="ENABLED",
            flexible_time_window=scheduler.CfnSchedule.FlexibleTimeWindowProperty(mode="OFF"),
            target=scheduler.CfnSchedule.TargetProperty(
                arn=self.workflow.state_machine.state_machine_arn,
                role_arn=self.scheduler_role.role_arn,
                input=json.dumps({"trigger_source": "eventbridge-scheduler"}),
                retry_policy=scheduler.CfnSchedule.RetryPolicyProperty(
                    maximum_retry_attempts=1,
                ),
            ),
        )
        default_policy = self.scheduler_role.node.try_find_child("DefaultPolicy")
        if isinstance(default_policy, iam.Policy):
            self.market_schedule.node.add_dependency(default_policy)

        # Non-secret stack outputs
        cdk.CfnOutput(
            self,
            "StateMachineArn",
            value=self.workflow.state_machine.state_machine_arn,
            description="ARN of the Trading-Lab Standard Step Functions state machine.",
        )
        cdk.CfnOutput(
            self,
            "StateMachineName",
            value=f"{service_slug}-pipeline",
            description="Name of the Trading-Lab Standard Step Functions state machine.",
        )
        cdk.CfnOutput(
            self,
            "ScheduleName",
            value=schedule_name,
            description="EventBridge Scheduler name triggering the trading workflow.",
        )
        cdk.CfnOutput(
            self,
            "ScheduleExpression",
            value=schedule_expression,
            description="EventBridge Scheduler cron expression (America/New_York).",
        )
        cdk.CfnOutput(
            self,
            "ScheduleTimezone",
            value=schedule_timezone,
            description="IANA timezone configured on EventBridge Scheduler.",
        )
        cdk.CfnOutput(
            self,
            "CheckMarketClockFunctionArn",
            value=self.check_market_clock_stage.function.function_arn,
            description="ARN of Stage 1 CheckMarketClock Lambda.",
        )
        cdk.CfnOutput(
            self,
            "EvaluateSignalsFunctionArn",
            value=self.evaluate_signals_stage.function.function_arn,
            description="ARN of Stage 2 EvaluateSignals Lambda.",
        )
        cdk.CfnOutput(
            self,
            "RunRiskGateFunctionArn",
            value=self.run_risk_gate_stage.function.function_arn,
            description="ARN of Stage 3 RunRiskGate Lambda.",
        )
        cdk.CfnOutput(
            self,
            "ExecuteOrdersFunctionArn",
            value=self.execute_orders_stage.function.function_arn,
            description="ARN of Stage 4 ExecuteOrders Lambda.",
        )


def create_app() -> cdk.App:
    """Instantiate and configure the CDK App from cdk.json context."""
    app = cdk.App()

    service_name = str(app.node.try_get_context("service_name") or "Trading Lab")
    service_slug = str(app.node.try_get_context("service_slug") or "trading-lab")
    package_name = str(app.node.try_get_context("package_name") or "trading_lab")
    python_version = str(app.node.try_get_context("python_version") or "3.14")
    aws_region = str(app.node.try_get_context("aws_region") or "us-west-2")
    shared_sns_topic_arn_ssm_param = str(
        app.node.try_get_context("shared_sns_topic_arn_ssm_param")
        or DEFAULT_SHARED_SNS_TOPIC_ARN_SSM_PARAM
    )
    shared_pydantic_layer_arn_ssm_param = str(
        app.node.try_get_context("shared_pydantic_layer_arn_ssm_param")
        or DEFAULT_SHARED_PYDANTIC_LAYER_ARN_SSM_PARAM
    )
    state_store_url_ssm_param = str(
        app.node.try_get_context("state_store_url_ssm_param")
        or DEFAULT_STATE_STORE_URL_SSM_PARAM
    )
    state_store_arn_ssm_param = str(
        app.node.try_get_context("state_store_arn_ssm_param")
        or DEFAULT_STATE_STORE_ARN_SSM_PARAM
    )
    reserved_concurrency = _parse_int(
        app.node.try_get_context("reserved_concurrency"),
        default=2,
    )
    schedule_expression = str(
        app.node.try_get_context("schedule_expression") or DEFAULT_SCHEDULE_EXPRESSION
    )
    schedule_timezone = str(
        app.node.try_get_context("schedule_timezone") or DEFAULT_SCHEDULE_TIMEZONE
    )
    post_open_wait_seconds = _parse_int(
        app.node.try_get_context("post_open_wait_seconds"),
        default=0,
    )
    ticker_allowlist = str(
        app.node.try_get_context("ticker_allowlist") or DEFAULT_WATCHLIST
    )
    benchmark_symbol = str(app.node.try_get_context("benchmark_symbol") or "SPY")
    enable_execution_summary_email = _parse_bool(
        app.node.try_get_context("enable_execution_summary_email"),
        default=False,
    )
    require_lambda_bundle = _parse_bool(
        os.getenv("REQUIRE_LAMBDA_BUNDLE"),
        default=False,
    )
    bootstrap_qualifier = str(
        app.node.try_get_context("@aws-cdk/core:bootstrapQualifier") or "agy01"
    ).strip()

    account = os.getenv("CDK_DEFAULT_ACCOUNT")
    env = (
        cdk.Environment(account=account, region=aws_region)
        if account
        else cdk.Environment(region=aws_region)
    )

    TradingPipelineStack(
        app,
        f"{service_slug}-stack",
        service_name=service_name,
        service_slug=service_slug,
        package_name=package_name,
        python_version=python_version,
        shared_sns_topic_arn_ssm_param=shared_sns_topic_arn_ssm_param,
        shared_pydantic_layer_arn_ssm_param=shared_pydantic_layer_arn_ssm_param,
        state_store_url_ssm_param=state_store_url_ssm_param,
        state_store_arn_ssm_param=state_store_arn_ssm_param,
        reserved_concurrency=reserved_concurrency,
        schedule_expression=schedule_expression,
        schedule_timezone=schedule_timezone,
        post_open_wait_seconds=post_open_wait_seconds,
        ticker_allowlist=ticker_allowlist,
        benchmark_symbol=benchmark_symbol,
        enable_execution_summary_email=enable_execution_summary_email,
        require_lambda_bundle=require_lambda_bundle,
        env=env,
        synthesizer=cdk.DefaultStackSynthesizer(qualifier=bootstrap_qualifier),
    )
    return app


def main() -> None:
    app = create_app()
    app.synth()


if __name__ == "__main__":
    main()
