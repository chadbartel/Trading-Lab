"""Zero-cost AWS Step Functions Standard Workflow construct for Trading-Lab."""

from __future__ import annotations

from aws_cdk import Duration, RemovalPolicy
from aws_cdk import aws_iam as iam
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from aws_cdk import aws_sns as sns
from aws_cdk import aws_stepfunctions as sfn
from aws_cdk import aws_stepfunctions_tasks as tasks
from constructs import Construct

TRANSIENT_RETRY_ERRORS: tuple[str, ...] = (
    "States.Timeout",
    "Lambda.ServiceException",
    "Lambda.TooManyRequestsException",
    "RetryableNetworkError",
)


class TradingStepFunctionsWorkflow(Construct):
    """Standard Step Functions State Machine orchestrating the 4-stage trading pipeline.

    State flow:
    CheckMarketClock -> IsMarketOpen
      - market_open == false -> MarketClosed (Succeed)
      - market_open == true & wait_seconds > 0 -> WaitForVolatilitySettle -> EvaluateSignals
      - market_open == true & wait_seconds == 0 -> EvaluateSignals
    EvaluateSignals -> RunRiskGate -> HasApprovedOrders
      - approved_orders non-empty -> ExecuteOrders
      - approved_orders empty -> NoTradesExecuted (Succeed)
    All Lambda Tasks have bounded exponential-backoff Retry with FULL jitter and
    Catch (States.ALL) -> NotifyFailure (native sns:Publish) -> WorkflowFailed (Fail).
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        service_slug: str,
        check_market_clock_fn: lambda_.IFunction,
        evaluate_signals_fn: lambda_.IFunction,
        run_risk_gate_fn: lambda_.IFunction,
        execute_orders_fn: lambda_.IFunction,
        shared_event_bus: sns.ITopic,
        timeout_minutes: int = 15,
    ) -> None:
        super().__init__(scope, construct_id)

        state_machine_name = f"{service_slug}-pipeline"

        self.log_group = logs.LogGroup(
            self,
            "StateMachineLogGroup",
            log_group_name=f"/aws/vendedlogs/states/{state_machine_name}",
            retention=logs.RetentionDays.TWO_WEEKS,
            removal_policy=RemovalPolicy.DESTROY,
        )

        self.execution_role = iam.Role(
            self,
            "StateMachineExecutionRole",
            assumed_by=iam.ServicePrincipal("states.amazonaws.com"),
            description=(
                "Least-privilege execution role for the Trading-Lab Standard Step Functions "
                "state machine."
            ),
        )

        # Terminal states
        market_closed = sfn.Succeed(
            self,
            "MarketClosed",
            comment="US equity market is closed; downstream compute skipped.",
        )
        no_trades_executed = sfn.Succeed(
            self,
            "NoTradesExecuted",
            comment="Risk gate approved zero orders; no broker submission performed.",
        )
        workflow_failed = sfn.Fail(
            self,
            "WorkflowFailed",
            error="TradingPipelineFailed",
            cause="Trading pipeline failed; failure alert published to shared-event-bus.",
        )

        # Native Step Functions SNS Publish failure notifier (no extra Lambda required).
        # Conforms strictly to aws-shared-infra EVENT_CONTRACT.md & email-dispatcher schemas.
        notify_failure = tasks.SnsPublish(
            self,
            "NotifyFailure",
            topic=shared_event_bus,
            message=sfn.TaskInput.from_object(
                {
                    "event_id": sfn.JsonPath.format(
                        "sfn-fail-{}",
                        sfn.JsonPath.string_at("$$.Execution.Name"),
                    ),
                    "timestamp": sfn.JsonPath.string_at("$$.State.EnteredTime"),
                    "source": service_slug,
                    "event_type": "notification.email.requested",
                    "schema_version": "1.0",
                    "data": {
                        "subject": sfn.JsonPath.format(
                            "[Trading-Lab] Pipeline Failure: {}",
                            sfn.JsonPath.string_at("$.error_info.Error"),
                        ),
                        "body": sfn.JsonPath.format(
                            "Trading-Lab Step Functions execution {} failed.\n"
                            "Error: {}\n"
                            "Cause: {}",
                            sfn.JsonPath.string_at("$$.Execution.Name"),
                            sfn.JsonPath.string_at("$.error_info.Error"),
                            sfn.JsonPath.string_at("$.error_info.Cause"),
                        ),
                        "body_format": "text",
                        "metadata": {
                            "service": service_slug,
                            "execution_name": sfn.JsonPath.string_at("$$.Execution.Name"),
                            "error": sfn.JsonPath.string_at("$.error_info.Error"),
                        },
                    },
                }
            ),
            message_attributes={
                "event_type": tasks.MessageAttribute(value="notification.email.requested"),
                "source": tasks.MessageAttribute(value=service_slug),
                "schema_version": tasks.MessageAttribute(value="1.0"),
            },
            result_path="$.notification_result",
        )
        notify_failure.add_retry(
            errors=["States.TaskFailed", "SNS.InternalErrorException"],
            interval=Duration.seconds(2),
            max_attempts=2,
            backoff_rate=2.0,
            jitter_strategy=sfn.JitterType.FULL,
        )
        notify_failure.add_catch(
            workflow_failed,
            errors=["States.ALL"],
            result_path="$.notify_error",
        )
        notify_failure.next(workflow_failed)

        # Stage Lambda Tasks with unified bounded Retry + Catch -> NotifyFailure
        def _build_stage_task(
            state_id: str,
            fn: lambda_.IFunction,
        ) -> tasks.LambdaInvoke:
            task = tasks.LambdaInvoke(
                self,
                state_id,
                lambda_function=fn,
                payload_response_only=True,
                retry_on_service_exceptions=False,
            )
            task.add_retry(
                errors=list(TRANSIENT_RETRY_ERRORS),
                interval=Duration.seconds(2),
                max_attempts=3,
                backoff_rate=2.0,
                jitter_strategy=sfn.JitterType.FULL,
            )
            task.add_catch(
                notify_failure,
                errors=["States.ALL"],
                result_path="$.error_info",
            )
            return task

        check_market_clock = _build_stage_task("CheckMarketClock", check_market_clock_fn)
        evaluate_signals = _build_stage_task("EvaluateSignals", evaluate_signals_fn)
        run_risk_gate = _build_stage_task("RunRiskGate", run_risk_gate_fn)
        execute_orders = _build_stage_task("ExecuteOrders", execute_orders_fn)

        wait_for_volatility_settle = sfn.Wait(
            self,
            "WaitForVolatilitySettle",
            time=sfn.WaitTime.seconds_path("$.wait_seconds"),
            comment="Optional post-open volatility settle delay before evaluating signals.",
        )

        # Choice 2: HasApprovedOrders
        has_approved_orders = (
            sfn.Choice(
                self,
                "HasApprovedOrders",
                comment="Proceed to ExecuteOrders only when approved_orders is non-empty.",
            )
            .when(sfn.Condition.is_present("$.approved_orders[0]"), execute_orders)
            .otherwise(no_trades_executed)
        )

        # Wire downstream chain
        wait_for_volatility_settle.next(evaluate_signals)
        evaluate_signals.next(run_risk_gate)
        run_risk_gate.next(has_approved_orders)

        # Choice 1: IsMarketOpen
        is_market_open = (
            sfn.Choice(
                self,
                "IsMarketOpen",
                comment="Skip closed market sessions and optionally wait for open settle.",
            )
            .when(sfn.Condition.boolean_equals("$.market_open", False), market_closed)
            .when(
                sfn.Condition.and_(
                    sfn.Condition.boolean_equals("$.market_open", True),
                    sfn.Condition.number_greater_than("$.wait_seconds", 0),
                ),
                wait_for_volatility_settle,
            )
            .otherwise(evaluate_signals)
        )

        definition_body = sfn.DefinitionBody.from_chainable(
            check_market_clock.next(is_market_open)
        )

        self.state_machine = sfn.StateMachine(
            self,
            "TradingPipelineStateMachine",
            state_machine_name=state_machine_name,
            state_machine_type=sfn.StateMachineType.STANDARD,
            definition_body=definition_body,
            timeout=Duration.minutes(timeout_minutes),
            role=self.execution_role,
            logs=sfn.LogOptions(
                destination=self.log_group,
                level=sfn.LogLevel.ERROR,
                include_execution_data=False,
            ),
        )
