"""Reusable zero-cost Python 3.14 ARM64 stage Lambda construct."""

from __future__ import annotations

from pathlib import Path

from aws_cdk import Duration, RemovalPolicy
from aws_cdk import aws_lambda as lambda_
from aws_cdk import aws_logs as logs
from constructs import Construct


def resolve_lambda_code_path(
    project_root: Path,
    *,
    package_name: str,
    require_bundle: bool = False,
) -> Path:
    """Resolve the Lambda asset directory, preferring the host-built ARM64 bundle.

    Uses ``build/lambda`` when ``./scripts/bundle_lambda.sh`` has staged ``trading_lab``
    and private pure-Python packages (``google-drive-client``) on the runner with zero Docker,
    and falls back to ``src/`` for offline ``pytest`` and ``cdk synth`` checks unless
    ``require_bundle=True``.
    """
    bundle_dir = project_root / "build" / "lambda"
    if (bundle_dir / package_name / "__init__.py").is_file():
        return bundle_dir
    if require_bundle:
        raise ValueError(
            f"Lambda bundle not found at '{bundle_dir}'. "
            "Run './scripts/bundle_lambda.sh' before deploying."
        )
    return project_root / "src"


class ZeroCostStageLambda(Construct):
    """Single-responsibility Python 3.14 ARM64 Lambda stage with zero-cost guardrails.

    Enforces:
    - Python 3.14 runtime + ARM64 Graviton2 architecture
    - Bounded memory (256-512 MB) and bounded stage timeout
    - Explicit CloudWatch LogGroup with 14-day retention
    - Explicit reserved concurrency ceiling
    - Shared Pydantic v2 runtime layer attachment (no heavy bundled wheels)
    - No VPC, no NAT Gateway, no Provisioned Concurrency, and no KMS CMK
    """

    def __init__(
        self,
        scope: Construct,
        construct_id: str,
        *,
        function_name: str,
        handler: str,
        code_path: Path | str,
        shared_layer: lambda_.ILayerVersion | None,
        python_version: str = "3.14",
        memory_size: int = 256,
        timeout_seconds: int = 30,
        reserved_concurrency: int = 2,
        environment: dict[str, str] | None = None,
    ) -> None:
        super().__init__(scope, construct_id)

        if reserved_concurrency < 1:
            raise ValueError("reserved_concurrency must be >= 1.")
        if not (128 <= memory_size <= 512):
            raise ValueError("memory_size must be between 128 and 512 MB for zero-cost stages.")

        runtime = lambda_.Runtime(f"python{python_version}", lambda_.RuntimeFamily.PYTHON)

        self.log_group = logs.LogGroup(
            self,
            "LogGroup",
            log_group_name=f"/aws/lambda/{function_name}",
            retention=logs.RetentionDays.TWO_WEEKS,
            removal_policy=RemovalPolicy.DESTROY,
        )

        layers = [shared_layer] if shared_layer is not None else None

        self.function = lambda_.Function(
            self,
            "Function",
            function_name=function_name,
            runtime=runtime,
            architecture=lambda_.Architecture.ARM_64,
            handler=handler,
            code=lambda_.Code.from_asset(
                str(code_path),
                exclude=["**/__pycache__", "*.pyc", ".pytest_cache", ".mypy_cache"],
            ),
            layers=layers,
            memory_size=memory_size,
            timeout=Duration.seconds(timeout_seconds),
            log_group=self.log_group,
            reserved_concurrent_executions=reserved_concurrency,
            environment=dict(environment or {}),
        )
