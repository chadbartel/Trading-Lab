# Trading-Lab

Autonomous, paper-only trading lab built with **Python 3.14+**, **Poetry**, **Pydantic v2**, **pytest**, **moto**, and **AWS CDK v2**, orchestrating its serverless trading pipeline via an **AWS Step Functions Standard Workflow** triggered by **EventBridge Scheduler** (`America/New_York`) while preserving the standalone homelab FastAPI/TimescaleDB dashboard.

---

## AWS Step Functions Standard Workflow Architecture

```mermaid
flowchart TD
    Sched["EventBridge Scheduler<br/>cron(0,30 9-15 ? * MON-FRI *)<br/>America/New_York"] --> Clock["CheckMarketClock<br/>(Lambda · 256MB · 30s · Read-Only)"]
    Clock --> IsOpen{"IsMarketOpen<br/>(Choice)"}
    IsOpen -- "market_open == false" --> Closed(["MarketClosed<br/>(Succeed)"])
    IsOpen -- "market_open == true<br/>& wait_seconds > 0" --> Wait["WaitForVolatilitySettle<br/>(Wait · SecondsPath: $.wait_seconds)"]
    IsOpen -- "market_open == true<br/>& wait_seconds == 0" --> Signals["EvaluateSignals<br/>(Lambda · 512MB · 90s · Read-Only)"]
    Wait --> Signals
    Signals --> Risk["RunRiskGate<br/>(Lambda · 256MB · 30s · Read-Only)"]
    Risk --> HasOrders{"HasApprovedOrders<br/>(Choice)"}
    HasOrders -- "approved_orders empty" --> NoTrades(["NoTradesExecuted<br/>(Succeed)"])
    HasOrders -- "approved_orders[0] present" --> Exec["ExecuteOrders<br/>(Lambda · 256MB · 60s · Idempotent)"]

    Clock -. "Catch States.ALL" .-> Notify["NotifyFailure<br/>(Native sns:Publish -> shared-event-bus<br/>event_type=notification.email.requested)"]
    Signals -. "Catch States.ALL" .-> Notify
    Risk -. "Catch States.ALL" .-> Notify
    Exec -. "Catch States.ALL" .-> Notify
    Notify --> Failed(["WorkflowFailed<br/>(Fail)"])
```

```text
EventBridge Scheduler (MON-FRI every 30m 09:00-15:30 America/New_York; active 09:30-15:30 ET)
  └─> [CheckMarketClock] ──> <IsMarketOpen?>
                                ├─ false ──────────────> (MarketClosed)
                                ├─ true & wait > 0 ────> [WaitForVolatilitySettle] ──┐
                                └─ true & wait == 0 ─────────────────────────────────┤
                                                                                     ▼
                                                                             [EvaluateSignals]
                                                                                     │
                                                                                     ▼
                                                                               [RunRiskGate]
                                                                                     │
                                                                                     ▼
                                                                           <HasApprovedOrders?>
                                                                            ├─ empty ────> (NoTradesExecuted)
                                                                            └─ non-empty ─> [ExecuteOrders]

  * Every Lambda Task has bounded Retry (States.Timeout, Lambda.ServiceException,
    Lambda.TooManyRequestsException, RetryableNetworkError; 3 attempts, 2x backoff, FULL jitter)
    and Catch (States.ALL) -> [NotifyFailure (native sns:Publish)] -> (WorkflowFailed).
```

---

## Monthly State-Transition Budget (AWS Always Free = 4,000 / month)

AWS Step Functions **Standard Workflows** include **4,000 state transitions/month** under the AWS Always Free tier (never `EXPRESS`, which has no Always Free tier).

| Scenario | Transitions / Run | Runs / Day | Monthly Transitions (22 trading days) | % of 4,000 Free Tier |
| --- | --- | --- | --- | --- |
| Pre-open check (`09:00` ET -> `MarketClosed`) | **4** | 1 | **88** | 2.2% |
| Open market run (`09:30–15:30` ET, `wait_seconds=0`) | **7** | 13 | **2,002** | 50.1% |
| **Default full-day 30-min schedule (`cron(0,30 9-15 ? * MON-FRI *)`)** | **4–7** | **14 (13 active)** | **~2,090** | **~52.3% ($0.00/mo)** |
| Full-day schedule with `WaitForVolatilitySettle` (`wait_seconds > 0`) | **4–8** | **14 (13 active)** | **~2,376** | **~59.4% ($0.00/mo)** |

### Optional Bounded `Map` Pattern (Future Per-Symbol Fan-Out)

Watchlist signal evaluation is intentionally **batched inside a single `EvaluateSignals` Lambda invocation** by default so daily runs consume only **7–8 transitions**. If you later expand the watchlist beyond a single Lambda's memory/timeout envelope on daily runs, you can replace `EvaluateSignals` with an **Inline `Map`** state (`MaxConcurrency: 4`) iterating over symbols (`N` symbols adds `~2N + 2` transitions per run; e.g., 20 symbols × 21 trading days ≈ 882 extra transitions/month — still well under the 4,000-transition Always Free budget). Avoid Distributed Map unless processing thousands of symbols.

---

## Zero-Cost & Security Guardrails (`$0.00/month`)

| Guardrail | Implementation |
| --- | --- |
| **State Machine Type** | `StateMachineType.STANDARD` (`timeout=15m`), `LogLevel.ERROR`, `IncludeExecutionData=False`, 14-day CloudWatch log retention |
| **Stage Lambdas** | Python 3.14, `ARM_64`, `256–512 MB`, bounded timeouts (`30s / 90s / 30s / 60s`), `ReservedConcurrentExecutions=2`, 14-day CloudWatch log retention, shared `shared-pydantic-py314-arm64` layer |
| **Least-Privilege Split** | **Only** `ExecuteOrders` receives `ORDER_EXECUTION_ENABLED="true"`, `/trading-lab/execution/*` SSM permissions, and `sns:Publish`; `CheckMarketClock`, `EvaluateSignals`, and `RunRiskGate` remain strictly read-only with respect to order placement |
| **Idempotency** | Deterministic `idempotency_key` (`tl-<YYYYMMDD>-<SYMBOL>-<SIDE>-<sha256[:12]>`) verified against `state-store-service` (SigV4 Function URL) and passed as Alpaca `client_order_id` so retries cannot double-submit |
| **Paper-Only Assertion** | Hard-enforced `PAPER_ONLY="true"` and `https://paper-api.alpaca.markets` host assertion |
| **IAM & Bootstrap** | Every IAM role (4 Lambdas + State Machine + Scheduler) attaches `antigravity-cdk-boundary`; CDK bootstrap qualifier `agy01`; zero static AWS keys in CI/CD (GitHub OIDC `github-actions-cdk-deploy`) |
| **Zero Paid Networking / KMS** | Zero `AWS::EC2::VPC`, zero `AWS::EC2::NatGateway`, zero `AWS::KMS::Key`, zero `AWS::Lambda::Url`, zero Provisioned Concurrency |
| **Native Failure Alerting** | `NotifyFailure` calls `arn:aws:states:::sns:publish` directly to `shared-event-bus` (`/shared/events/bus-topic-arn`) with `MessageAttributes` (`event_type="notification.email.requested"`, `source="trading-lab"`, `schema_version="1.0"`) for `$0` attribute filtering by `email-dispatcher` |
| **Non-Blocking Sheets Logging** | `RunRiskGate` and `ExecuteOrders` attach the provider-owned `google-drive-service-invoker` `ManagedPolicy` (zero hardcoded `google-drive-service` Lambda ARNs) and batch-append blocked decisions and executed trades via `google-drive-client` (`v0.2.0`) inside `client.best_effort()` without adding Step Functions states |

---

## SOLID Package Layout

- `src/trading_lab/schemas.py` — Strict Pydantic v2 (`extra="forbid"`) ASL stage payload contracts (`RunContext`, `MarketClockOutput`, `SignalEvaluationOutput`, `RiskGateOutput`, `OrderExecutionOutput`), deterministic `build_order_idempotency_key()`, and `EventEnvelope` / `EmailNotificationPayload`.
- `src/trading_lab/ports.py` — SOLID `Protocol` interfaces (`MarketClockPort`, `MarketDataPort`, `SignalGeneratorPort`, `PortfolioReadPort`, `RiskEnginePort`, `BrokerExecutionPort`, `StateStorePort`, `NotifierPort`, `ParameterStorePort`) and `RetryableNetworkError`.
- `src/trading_lab/adapters/` — Pure stdlib + Pydantic + `boto3` adapters (`core.py` for SSM/SigV4/SNS/Alpaca/Yahoo/virtual ledger, plus `google_sheets_logger.py` for non-blocking `google-drive-client` `v0.2.0` append-only sheet logging).
- `src/trading_lab/workflow.py` — Single-responsibility stage services (`MarketClockStageService`, `SignalEvaluationStageService`, `RiskGateStageService`, `OrderExecutionStageService`) reusing `trading_lab.quant` (`RealizedVolRegimeClassifier`, `CompositeQuantEvaluator`, `deduplicate_daily_bars`, `REGIME_MULTIPLIERS`).
- `src/trading_lab/handlers/` — Thin Lambda entrypoints (`check_market_clock.py`, `evaluate_signals.py`, `run_risk_gate.py`, `execute_orders.py`).
- `infra/` — AWS CDK v2 stack (`infra/app.py`, `infra/constructs/stage_lambda.py`, `infra/constructs/trading_workflow.py`).
- `src/trading_lab/{analytics,domain,execution,interfaces,llm,persistence,providers,quant,risk,scheduler,services,web}/` — Existing homelab FastAPI/TimescaleDB/Ollama stack (preserved and tested).

---

## Local Development & Verification (Python 3.14+)

```bash
poetry env use python3.14
poetry install
./scripts/verify.sh
```

`./scripts/verify.sh` runs:
1. `poetry run ruff check .`
2. `poetry run mypy src`
3. `poetry run pytest`
4. `poetry run cdk synth --quiet`

### Private Package Auth & Runner-Side ARM64 Lambda Bundling

`Trading-Lab` depends on the private `google-drive-client` (`v0.2.0`) package. CI and deploy workflows (`.github/workflows/cdk-deploy.yml`) use the repository secret `PRIVATE_PACKAGES_PAT` to configure Git `insteadOf` credentials before `poetry install`, then run `./scripts/bundle_lambda.sh` to stage `trading_lab` + `google_drive_client` into `build/lambda/` without Docker and deploy with `REQUIRE_LAMBDA_BUNDLE=true`.

```bash
# Bundle ARM64 Lambda code locally (requires git access to private chadbartel repos)
./scripts/bundle_lambda.sh
REQUIRE_LAMBDA_BUNDLE=true poetry run cdk synth --quiet
```

---

## Manual Test Execution (Post-Deploy AWS CLI)

After merging to `main` (deployed automatically via `.github/workflows/cdk-deploy.yml` using GitHub OIDC), trigger a manual dry-run or live paper execution via AWS CLI:

```bash
# 1. Resolve the deployed State Machine ARN from CloudFormation outputs
STATE_MACHINE_ARN=$(aws cloudformation describe-stacks \
  --region us-west-2 \
  --stack-name trading-lab-stack \
  --query "Stacks[0].Outputs[?OutputKey=='StateMachineArn'].OutputValue" \
  --output text)

# 2. Start a standard execution (respects live market clock)
EXECUTION_ARN=$(aws stepfunctions start-execution \
  --region us-west-2 \
  --state-machine-arn "${STATE_MACHINE_ARN}" \
  --name "manual-test-$(date -u +%Y%m%dT%H%M%SZ)" \
  --input '{"trigger_source":"manual","wait_seconds_override":0}' \
  --query "executionArn" \
  --output text)

# Optional: Force downstream stage verification when market is closed
# --input '{"trigger_source":"manual","force_market_open":true,"wait_seconds_override":0}'

# 3. Inspect execution status and state transition history
aws stepfunctions describe-execution \
  --region us-west-2 \
  --execution-arn "${EXECUTION_ARN}"

aws stepfunctions get-execution-history \
  --region us-west-2 \
  --execution-arn "${EXECUTION_ARN}" \
  --reverse-order \
  --max-results 25
```

### Optional Out-of-Band Alpaca Paper SSM Parameters

If you want `CheckMarketClock` and `ExecuteOrders` to call the live Alpaca Paper API (`https://paper-api.alpaca.markets`) instead of the built-in local session clock and virtual paper ledger, seed Standard-tier `SecureString` parameters out-of-band (never commit keys to git):

- Read-only clock path: `/trading-lab/clock/alpaca-api-key`, `/trading-lab/clock/alpaca-secret-key`
- Execution-only path: `/trading-lab/execution/alpaca-api-key`, `/trading-lab/execution/alpaca-secret-key`

---

## Homelab Deployment (Existing Stack)

The local FastAPI + TimescaleDB + Ollama deployment on `monolith` (`192.168.1.17`) remains managed by `../Homelab-Ansible` (`roles/trading_lab`, `--tags trading_lab`) at `https://trading.chadbartel.duckdns.org`.
