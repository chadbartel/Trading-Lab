#!/usr/bin/env bash
set -euo pipefail

# Host/runner-side ARM64 Lambda bundler (zero Docker, inherits host git auth for private repos).
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${REPO_ROOT}/build/lambda"
PACKAGE_NAME="trading_lab"
PYTHON_VERSION="${LAMBDA_PYTHON_VERSION:-3.14}"
INCLUDE_PYDANTIC="${INCLUDE_PYDANTIC:-0}"
ALLOW_SOURCE_FALLBACK="${ALLOW_SOURCE_FALLBACK:-0}"

echo "==> Bundling ${PACKAGE_NAME} for Python ${PYTHON_VERSION} (ARM64) into ${BUILD_DIR}..."
rm -rf "${BUILD_DIR}"
mkdir -p "${BUILD_DIR}"

cp -R "${REPO_ROOT}/src/${PACKAGE_NAME}" "${BUILD_DIR}/${PACKAGE_NAME}"
# Exclude homelab-only FastAPI/TimescaleDB/APScheduler modules from the AWS Lambda zip.
rm -rf \
  "${BUILD_DIR}/${PACKAGE_NAME}/web" \
  "${BUILD_DIR}/${PACKAGE_NAME}/persistence" \
  "${BUILD_DIR}/${PACKAGE_NAME}/scheduler" \
  "${BUILD_DIR}/${PACKAGE_NAME}/llm"

# Classify Lambda runtime dependencies from pyproject.toml using stdlib tomllib.
PYPI_SPECS=()
VCS_SPECS=()

while IFS=$'\t' read -r kind spec; do
  [[ -z "${kind}" ]] && continue
  if [[ "${kind}" == "vcs" ]]; then
    VCS_SPECS+=("${spec}")
  elif [[ "${kind}" == "pypi" ]]; then
    PYPI_SPECS+=("${spec}")
  fi
done < <(
  REPO_ROOT="${REPO_ROOT}" INCLUDE_PYDANTIC="${INCLUDE_PYDANTIC}" python3 - <<'PYEOF'
import json
import os
import re
import tomllib
from pathlib import Path

repo_root = Path(os.environ["REPO_ROOT"])
include_pydantic = os.environ.get("INCLUDE_PYDANTIC", "0").strip().lower() in {"1", "true", "yes"}

pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
cdk_path = repo_root / "cdk.json"
has_shared_pydantic_layer = False
if cdk_path.is_file():
    cdk_ctx = json.loads(cdk_path.read_text(encoding="utf-8")).get("context", {})
    has_shared_pydantic_layer = bool(
        str(cdk_ctx.get("shared_pydantic_layer_arn_ssm_param") or "").strip()
    )

# Exclude Lambda-provided boto3 stack, shared-layer pydantic, and homelab-only deps.
skip_names = {
    "python",
    "boto3",
    "botocore",
    "s3transfer",
    "jmespath",
    "urllib3",
    "python-dateutil",
    "six",
    "alpaca-py",
    "fastapi",
    "uvicorn",
    "httpx",
    "sqlalchemy",
    "psycopg",
    "apscheduler",
    "pydantic-settings",
    "feedparser",
    "jinja2",
    "tzdata",
}
if has_shared_pydantic_layer and not include_pydantic:
    skip_names.update(
        {
            "pydantic",
            "pydantic-core",
            "annotated-types",
            "typing-extensions",
            "typing-inspection",
        }
    )


def normalize_name(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name.strip().lower())


seen_names: set[str] = set()

# Process [tool.poetry.dependencies] and [tool.poetry.group.aws.dependencies] first
# so AWS-only private git/vcs packages (e.g. google-drive-client) are bundled for Lambda
# while staying excluded from monolith Docker `poetry install --only main`.
poetry_cfg = pyproject.get("tool", {}).get("poetry", {})
poetry_deps = {}
poetry_deps.update(poetry_cfg.get("dependencies", {}))
poetry_deps.update(poetry_cfg.get("group", {}).get("aws", {}).get("dependencies", {}))
for raw_name, spec in poetry_deps.items():
    pkg_name = normalize_name(str(raw_name))
    if pkg_name in skip_names:
        continue
    if isinstance(spec, dict):
        if spec.get("optional"):
            continue
        if "git" in spec:
            git_url = str(spec["git"]).strip()
            ref = str(spec.get("tag") or spec.get("rev") or spec.get("branch") or "").strip()
            vcs_url = f"git+{git_url}" + (f"@{ref}" if ref else "")
            seen_names.add(pkg_name)
            print(f"vcs\t{vcs_url}")
            continue
        version = str(spec.get("version") or "").strip()
        if version:
            seen_names.add(pkg_name)
            print(f"pypi\t{raw_name}{version if version[0] in '<>=!~' else '==' + version}")
    elif isinstance(spec, str):
        cleaned_ver = spec.strip()
        seen_names.add(pkg_name)
        if cleaned_ver == "*":
            print(f"pypi\t{raw_name}")
        else:
            print(
                f"pypi\t{raw_name}"
                f"{cleaned_ver if cleaned_ver[0] in '<>=!~' else '==' + cleaned_ver}"
            )


def emit_pep508(raw_spec: str) -> None:
    cleaned = raw_spec.strip()
    if not cleaned:
        return
    name_match = re.match(r"^([A-Za-z0-9_.-]+)", cleaned)
    if not name_match:
        return
    pkg_name = normalize_name(name_match.group(1))
    if pkg_name in skip_names or pkg_name in seen_names:
        return
    seen_names.add(pkg_name)
    if " @ " in cleaned and ("git+" in cleaned or "http://" in cleaned or "https://" in cleaned):
        target = cleaned.split(" @ ", 1)[1].strip()
        print(f"vcs\t{target}")
    else:
        print(f"pypi\t{cleaned}")


for dep in pyproject.get("project", {}).get("dependencies", []):
    if isinstance(dep, str):
        emit_pep508(dep)
PYEOF
)

PIP_CMD=(python3 -m pip)
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]] && "${REPO_ROOT}/.venv/bin/python" -m pip --version >/dev/null 2>&1; then
  PIP_CMD=("${REPO_ROOT}/.venv/bin/python" -m pip)
fi

if [[ "${#PYPI_SPECS[@]}" -gt 0 ]]; then
  echo "==> Installing ARM64 wheels for PyPI dependencies: ${PYPI_SPECS[*]}"
  if ! "${PIP_CMD[@]}" install \
    --platform manylinux2014_aarch64 \
    --implementation cp \
    --python-version "${PYTHON_VERSION}" \
    --only-binary=:all: \
    --upgrade \
    --no-cache-dir \
    --target "${BUILD_DIR}" \
    "${PYPI_SPECS[@]}"; then
    if [[ "${ALLOW_SOURCE_FALLBACK}" == "1" ]]; then
      echo "==> Wheel-only install failed; falling back to pure-Python sdist install..."
      "${PIP_CMD[@]}" install \
        --upgrade \
        --no-cache-dir \
        --target "${BUILD_DIR}" \
        "${PYPI_SPECS[@]}"
    else
      echo "ERROR: ARM64 wheel install failed. Set ALLOW_SOURCE_FALLBACK=1 for pure-Python sdists." >&2
      exit 1
    fi
  fi
fi

if [[ "${#VCS_SPECS[@]}" -gt 0 ]]; then
  echo "==> Installing host-side VCS/private Python packages (no Docker): ${VCS_SPECS[*]}"
  "${PIP_CMD[@]}" install \
    --no-deps \
    --upgrade \
    --no-cache-dir \
    --target "${BUILD_DIR}" \
    "${VCS_SPECS[@]}"
fi

find "${BUILD_DIR}" -type d -name "__pycache__" -prune -exec rm -rf {} +
find "${BUILD_DIR}" -type f -name "*.pyc" -delete

if [[ ! -f "${BUILD_DIR}/${PACKAGE_NAME}/__init__.py" ]]; then
  echo "ERROR: Bundled package missing at ${BUILD_DIR}/${PACKAGE_NAME}/__init__.py" >&2
  exit 1
fi
if [[ ! -f "${BUILD_DIR}/google_drive_client/__init__.py" ]]; then
  echo "ERROR: google_drive_client missing from ${BUILD_DIR}" >&2
  exit 1
fi

echo "==> Lambda bundle ready at ${BUILD_DIR}"
