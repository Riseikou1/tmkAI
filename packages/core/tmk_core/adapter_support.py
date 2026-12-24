"""Validation and normalized errors shared by inference adapters."""

import json

import httpx
from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from referencing import Registry
from referencing.exceptions import Unresolvable

from tmk_core.inference import Capabilities, ProviderError, Response, Usage

REFUSAL = "The model declined to answer."


def check_request(capabilities: Capabilities, tools, schema, *, combine=False):
    if not capabilities.text or (tools and not capabilities.tools):
        raise ProviderError("unsupported", "The selected model does not support this request.")
    if schema is not None:
        if not capabilities.structured_outputs or (tools and not combine):
            raise ProviderError(
                "unsupported",
                "The selected model does not support structured output for this request.",
            )
        try:
            Draft202012Validator.check_schema(schema)
        except SchemaError:
            raise ProviderError("invalid_request", "The output schema is invalid.") from None


def malformed(usage=None):
    return ProviderError("invalid_response", "The model returned an invalid response.", usage)


def incomplete(usage=None):
    return ProviderError("incomplete_response", "The model response was incomplete.", usage)


def token_count(value):
    if value is None:
        return None
    if type(value) is not int or value < 0:
        raise malformed()
    return value


def usage_counts(input_tokens=None, output_tokens=None):
    if input_tokens is None and output_tokens is None:
        return None
    return Usage(input_tokens=token_count(input_tokens), output_tokens=token_count(output_tokens))


def complete_response(message, usage, schema, refusal=None):
    structured = None
    if not message.calls and not message.content.strip():
        raise malformed(usage)
    if schema is not None and not message.calls and not refusal:
        try:
            structured = json.loads(message.content, parse_constant=reject_constant)
            Draft202012Validator(schema, registry=Registry()).validate(structured)
        except (ValueError, ValidationError, Unresolvable, RecursionError):
            raise ProviderError(
                "invalid_output", "Model output failed schema validation.", usage
            ) from None
    return Response(message=message, usage=usage, structured=structured, refusal=refusal)


def reject_constant(value):
    raise ValueError("Invalid JSON constant")


def status_error(status, label):
    if status in (401, 403):
        return ProviderError("provider_auth", f"{label} authentication or access failed.")
    if status == 429:
        return ProviderError("provider_rate_limit", f"{label} rate limit reached.")
    if status == 404:
        return ProviderError("model_unavailable", f"The selected model is unavailable on {label}.")
    if status in (408, 504):
        return ProviderError("provider_timeout", "The model request timed out.")
    if status in (400, 422):
        return ProviderError("invalid_request", f"{label} rejected the inference request.")
    if status in (502, 503, 529):
        return ProviderError("provider_unavailable", f"{label} is unavailable.")
    return ProviderError("provider_failure", f"{label} could not complete the request.")


def connection_error(label):
    return ProviderError("provider_unavailable", f"Could not connect to {label}.")


async def request_json(client: httpx.AsyncClient, method, path, label, **options):
    try:
        response = await client.request(method, path, **options)
        response.raise_for_status()
    except httpx.TimeoutException:
        raise ProviderError("provider_timeout", "The model request timed out.") from None
    except httpx.HTTPStatusError as exc:
        raise status_error(exc.response.status_code, label) from None
    except httpx.RequestError:
        raise connection_error(label) from None
    try:
        data = response.json()
    except ValueError:
        raise malformed() from None
    if not isinstance(data, dict):
        raise malformed()
    return data
