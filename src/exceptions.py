"""Typed exceptions for the serverless document processing pipeline."""


class PipelineError(Exception):
    """Base error with HTTP status mapping and safe error code."""

    status_code: int = 500
    error_code: str = "PIPELINE_ERROR"

    def __init__(
        self,
        message: str,
        *,
        error_code: str | None = None,
        status_code: int | None = None,
        detail: str | None = None,
    ):
        super().__init__(message)
        if error_code is not None:
            self.error_code = error_code
        if status_code is not None:
            self.status_code = status_code
        self.detail: str | None = detail


class InputValidationError(PipelineError):
    status_code = 400
    error_code = "INPUT_VALIDATION_ERROR"


class DocumentReadError(PipelineError):
    status_code = 422
    error_code = "DOCUMENT_READ_ERROR"


class ProviderConfigError(PipelineError):
    status_code = 400
    error_code = "PROVIDER_CONFIG_ERROR"


class ProviderAuthError(PipelineError):
    status_code = 502
    error_code = "PROVIDER_AUTH_ERROR"


class ProviderRateLimitError(PipelineError):
    status_code = 429
    error_code = "PROVIDER_RATE_LIMIT"


class ProviderTransientError(PipelineError):
    status_code = 502
    error_code = "PROVIDER_TRANSIENT_ERROR"


class SchemaValidationError(PipelineError):
    status_code = 422
    error_code = "SCHEMA_VALIDATION_ERROR"


class PipelineTimeoutError(PipelineError):
    status_code = 504
    error_code = "PIPELINE_TIMEOUT"
