from datetime import UTC, datetime
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    HttpUrl,
    SecretStr,
    StringConstraints,
    field_validator,
    model_validator,
)

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=160)]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Purpose = Literal["quantization", "devices", "deployment"]
NumberOrLabel = str | int | None


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DeploymentInput(Contract):
    name: Label
    endpoint: HttpUrl
    served_model_id: Label
    model_name: Label | None = None
    model_revision: Label | None = None
    precision: Label | None = None
    runtime: Label | None = None
    device_type: Label | None = None
    device_count: int | None = Field(default=None, ge=1)
    tokenizer_revision: Label | None = None
    chat_template_sha256: Sha256 | None = None
    api_key_env: Annotated[str, StringConstraints(pattern=r"^MODELCALIPER_KEY_[A-Z0-9_]+$")] | None = None
    simulated: bool = False
    request_usage: bool = True
    thinking_control: Literal["unknown", "template", "top_level", "always_on", "always_off"] = "unknown"
    context_window: int | None = Field(default=None, ge=1)
    thinking_budget_parameter: Literal["none", "thinking_budget", "chat_template_kwargs.thinking_budget"] = (
        "none"
    )
    output_limit: int | None = Field(default=None, ge=1)
    max_tokens_parameter: Literal["max_tokens", "max_completion_tokens"] = "max_tokens"

    @field_validator("endpoint")
    @classmethod
    def endpoint_has_no_credentials(cls, endpoint: HttpUrl) -> HttpUrl:
        if any(
            value is not None
            for value in (endpoint.username, endpoint.password, endpoint.query, endpoint.fragment)
        ):
            raise ValueError("Use an HTTP(S) endpoint without credentials, query, or fragment.")
        return endpoint

    @property
    def api_origin(self) -> tuple[str, str | None, int | None]:
        return self.endpoint.scheme, self.endpoint.host, self.endpoint.port


class DeploymentWrite(DeploymentInput):
    api_key: SecretStr | None = Field(default=None, exclude=True)

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, key: SecretStr | None) -> SecretStr | None:
        if key is None:
            return None
        value = key.get_secret_value().strip()
        if not 1 <= len(value) <= 8192 or any(not 33 <= ord(char) <= 126 for char in value):
            raise ValueError("Enter an API key without spaces or control characters.")
        return SecretStr(value)

    @model_validator(mode="after")
    def validate_credential_source(self) -> "DeploymentWrite":
        if self.api_key_env and "api_key" in self.model_fields_set:
            raise ValueError("Choose one authentication source.")
        return self


class Deployment(DeploymentInput):
    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    has_api_key: bool = False


class AcceptanceLimits(Contract):
    max_quality_drop_pp: float | None = Field(default=None, ge=0, le=100)
    max_p95_first_answer_ms: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    min_request_success_rate: float | None = Field(default=None, ge=0, le=1)


class ExperimentSettings(Contract):
    name: Label
    purpose: Purpose
    dataset_id: Label
    dataset_revision: Label
    quality_max_output_tokens: int = Field(default=2048, ge=1, le=131072)
    limits: AcceptanceLimits = Field(default_factory=AcceptanceLimits)


class ExperimentInput(ExperimentSettings):
    baseline_id: UUID
    candidate_id: UUID

    @model_validator(mode="after")
    def require_distinct_deployments(self) -> "ExperimentInput":
        if self.baseline_id == self.candidate_id:
            raise ValueError("Choose two different deployment records.")
        return self


class Workload(Contract):
    name: str
    target_input_tokens: int
    max_output_tokens: int
    concurrency: tuple[int, ...]
    requests_per_level: int


class FieldDifference(Contract):
    field: str
    baseline: NumberOrLabel
    candidate: NumberOrLabel
    expected: bool


class Comparison(Contract):
    status: Literal["aligned_on_declared_fields", "review_required", "deployment_only"]
    differences: list[FieldDifference]
    missing_fields: list[str]
    expected_change_observed: bool


class Experiment(ExperimentSettings):
    id: UUID = Field(default_factory=uuid4)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    status: Literal["planned"] = "planned"
    baseline: Deployment
    candidate: Deployment
    workloads: list[Workload]
    comparison: Comparison


CONTROLLED_FIELDS = (
    "model_name",
    "model_revision",
    "precision",
    "runtime",
    "device_type",
    "device_count",
    "tokenizer_revision",
    "chat_template_sha256",
)
EXPECTED_CHANGES = {
    "quantization": {"precision"},
    "devices": {"device_type", "device_count"},
    "deployment": set(CONTROLLED_FIELDS),
}


def make_experiment(draft: ExperimentInput, baseline: Deployment, candidate: Deployment) -> Experiment:
    expected = EXPECTED_CHANGES[draft.purpose]
    differences = []
    missing = []
    for field in CONTROLLED_FIELDS:
        reference, variation = getattr(baseline, field), getattr(candidate, field)
        if reference is None or variation is None:
            missing.append(field)
        if reference != variation:
            differences.append(
                FieldDifference(
                    field=field,
                    baseline=reference,
                    candidate=variation,
                    expected=field in expected,
                )
            )

    expected_change_observed = any(item.expected for item in differences)
    if draft.purpose == "deployment":
        status = "deployment_only"
    elif missing or not expected_change_observed or any(not item.expected for item in differences):
        status = "review_required"
    else:
        status = "aligned_on_declared_fields"

    return Experiment(
        **draft.model_dump(exclude={"baseline_id", "candidate_id"}),
        baseline=baseline,
        candidate=candidate,
        workloads=[
            Workload(
                name="short",
                target_input_tokens=512,
                max_output_tokens=128,
                concurrency=(1, 2, 4),
                requests_per_level=20,
            ),
            Workload(
                name="long",
                target_input_tokens=4096,
                max_output_tokens=256,
                concurrency=(1, 2, 4),
                requests_per_level=20,
            ),
        ],
        comparison=Comparison(
            status=status,
            differences=differences,
            missing_fields=missing,
            expected_change_observed=expected_change_observed,
        ),
    )
