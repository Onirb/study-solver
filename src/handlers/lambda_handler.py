"""AWS Lambda entry point supporting API Gateway HTTP POST, direct invocation, and SQS."""

from __future__ import annotations

import json
import os
from typing import Any

from pydantic import ValidationError

from src.ai.schemas import PipelineRequest
from src.exceptions import InputValidationError, PipelineError
from src.handlers.default_pipeline import run_pipeline
from src.services.logger import SafeJsonLogger

CORS_HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "Content-Type,x-api-key",
}


def _extract_payload(event: dict[str, Any]) -> dict[str, Any]:
    if "Records" in event and isinstance(event["Records"], list):
        if not event["Records"]:
            raise InputValidationError("Evento SQS sem registros.")
        body = event["Records"][0].get("body", "")
        try:
            parsed = json.loads(body) if isinstance(body, str) else body
        except json.JSONDecodeError as exc:
            raise InputValidationError("Corpo SQS deve ser JSON válido.") from exc
        if not isinstance(parsed, dict):
            raise InputValidationError("Payload SQS deve ser um objeto JSON.")
        return parsed

    if "body" in event:
        raw_body = event["body"]
        if isinstance(raw_body, dict):
            return raw_body
        if isinstance(raw_body, str):
            try:
                parsed = json.loads(raw_body)
            except json.JSONDecodeError as exc:
                raise InputValidationError("Corpo HTTP deve ser JSON válido.") from exc
            if not isinstance(parsed, dict):
                raise InputValidationError("Corpo JSON deve ser um objeto.")
            return parsed
        raise InputValidationError("Formato de body inválido.")

    return event


def _json_response(status_code: int, payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "statusCode": status_code,
        "headers": CORS_HEADERS,
        "body": json.dumps(payload, ensure_ascii=False),
    }


def handler(event: dict[str, Any], context: Any = None) -> dict[str, Any]:
    aws_req_id = getattr(context, "aws_request_id", None) or "local-invocation"
    stage = os.getenv("STAGE", "dev")
    logger = SafeJsonLogger(request_id=aws_req_id, stage=stage)

    try:
        raw_payload = _extract_payload(event if isinstance(event, dict) else {})
        req = PipelineRequest.model_validate(raw_payload)
        if not req.request_id:
            req.request_id = aws_req_id
        res = run_pipeline(req)
        return _json_response(200, res.model_dump())

    except ValidationError as exc:
        logger.log("HANDLER_ERROR", level="WARNING", status="error", error_code="INPUT_VALIDATION_ERROR")
        return _json_response(
            400,
            {
                "error_code": "INPUT_VALIDATION_ERROR",
                "message": "Parâmetros de entrada inválidos.",
                "details": [e.get("msg", "invalid") for e in exc.errors()],
            },
        )
    except PipelineError as exc:
        logger.log("HANDLER_ERROR", level="WARNING", status="error", error_code=exc.error_code)
        return _json_response(
            exc.status_code,
            {
                "error_code": exc.error_code,
                "message": str(exc),
            },
        )
    except Exception:
        logger.log("HANDLER_ERROR", level="ERROR", status="error", error_code="INTERNAL_ERROR")
        return _json_response(
            500,
            {
                "error_code": "INTERNAL_ERROR",
                "message": "Erro interno ao processar o documento.",
            },
        )
