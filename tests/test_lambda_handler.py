"""Tests for AWS Lambda handler (API Gateway POST, direct invoke, SQS, and safe errors)."""

from __future__ import annotations

import base64
import json

from src.handlers.lambda_handler import handler


class DummyContext:
    aws_request_id = "aws-req-123"


def _payload() -> dict:
    txt = "Calcule m = 2 kg e v = 6 m/s."
    return {
        "filename": "questao.txt",
        "content_base64": base64.b64encode(txt.encode("utf-8")).decode("ascii"),
        "provider": "mock",
        "output_format": "none",
    }


def test_lambda_handler_api_gateway_direct_and_sqs():
    # API Gateway POST
    r_apigw = handler({"body": json.dumps(_payload())}, DummyContext())
    assert r_apigw["statusCode"] == 200
    body_apigw = json.loads(r_apigw["body"])
    assert body_apigw["request_id"] == "aws-req-123"
    assert body_apigw["solved_items"][0]["answer_value"] == 36.0
    assert body_apigw["solved_items"][0]["verification_status"] == "verified"

    # Direct invoke
    r_direct = handler(_payload(), DummyContext())
    assert r_direct["statusCode"] == 200

    # SQS
    r_sqs = handler({"Records": [{"body": json.dumps(_payload())}]}, DummyContext())
    assert r_sqs["statusCode"] == 200


def test_lambda_handler_returns_safe_400_without_stacktrace():
    res = handler({"body": json.dumps({"filename": "../etc/passwd", "content_base64": "YWJj"})}, DummyContext())
    assert res["statusCode"] == 400
    body = json.loads(res["body"])
    assert body["error_code"] == "INPUT_VALIDATION_ERROR"
    assert "Traceback" not in res["body"]
