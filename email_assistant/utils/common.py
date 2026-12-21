"""Common response helpers, status codes, and error classes for controllers."""

from enum import IntEnum
from typing import Any
from django.http import JsonResponse as DjangoJsonResponse


class ErrorCode(IntEnum):
    success = 0
    badRequest = 400
    unauthorized = 401
    forbidden = 403
    notFound = 404
    conflict = 409
    internalServerError = 500


class HttpStatus(IntEnum):
    ok = 200
    created = 201
    noContent = 204
    badRequest = 400
    unauthorized = 401
    forbidden = 403
    notFound = 404
    conflict = 409
    internalServerError = 500


def to_http_status(code: ErrorCode | int) -> int:
    try:
        c = int(code)
    except (ValueError, TypeError):
        return HttpStatus.internalServerError.value

    if c == ErrorCode.success:
        return HttpStatus.ok.value
    elif c == ErrorCode.badRequest:
        return HttpStatus.badRequest.value
    elif c == ErrorCode.unauthorized:
        return HttpStatus.unauthorized.value
    elif c == ErrorCode.forbidden:
        return HttpStatus.forbidden.value
    elif c == ErrorCode.notFound:
        return HttpStatus.notFound.value
    elif c == ErrorCode.conflict:
        return HttpStatus.conflict.value
    else:
        return HttpStatus.internalServerError.value


toHttpStatus = to_http_status


class AppError(Exception):
    """An exception carrying an ErrorCode for controllers to map into responses."""
    def __init__(self, message: str, code: ErrorCode = ErrorCode.badRequest, *args):
        super().__init__(message, *args)
        self.message = message
        self.code = code


def build_error(message: str, code: ErrorCode = ErrorCode.badRequest) -> AppError:
    return AppError(message, code)


buildError = build_error


def _format_error_detail(detail: Any) -> str:
    unnamed = ("detail", "non_field_errors")
    if isinstance(detail, dict):
        for field, value in detail.items():
            msg = _format_error_detail(value)
            return msg if field in unnamed else f"{field}: {msg}"
        return "Invalid request"
    if isinstance(detail, list):
        return _format_error_detail(detail[0]) if detail else "Invalid request"
    return str(detail)


def _format_error_message(err: Any, message: str) -> str:
    if hasattr(err, "detail"):
        return _format_error_detail(err.detail)
    if isinstance(err, dict):
        return _format_error_detail(err)
    if isinstance(message, str) and ("ErrorDetail(" in message or message.startswith("{'")):
        import ast
        import re
        try:
            cleaned = re.sub(r"ErrorDetail\(string=['\"](.*?)['\"], code=['\"].*?['\"]\)", r"'\1'", message)
            parsed = ast.literal_eval(cleaned)
            if isinstance(parsed, dict):
                return _format_error_detail(parsed)
        except Exception:
            pass
    return str(message if message is not None else (err or "Error"))


class ResponseHelper:
    """Standard response helper for all API controllers."""

    def success(
        self,
        message: str = "Success",
        response_code: ErrorCode = ErrorCode.success,
        data: Any = None,
    ) -> dict:
        code_val = int(response_code)
        return {
            "response_code": code_val,
            "success": True,
            "status_code": to_http_status(code_val),
            "message": message,
            "result": data if data is not None else None,
            "error_message": None,
        }

    def error(
        self,
        message: str = "Error",
        response_code: ErrorCode = ErrorCode.badRequest,
        error: Any = None,
    ) -> dict:
        try:
            code_val = int(response_code)
        except (TypeError, ValueError):
            code_val = ErrorCode.badRequest.value
        if hasattr(error, "status_code") and isinstance(error.status_code, int):
            code_val = error.status_code
        elif hasattr(error, "code") and isinstance(error.code, (int, ErrorCode)):
            code_val = int(error.code)
        elif isinstance(message, str) and ("ErrorDetail(" in message or message.startswith("{'")):
            code_val = ErrorCode.badRequest

        http_status = to_http_status(code_val)
        if http_status == HttpStatus.internalServerError.value:
            formatted_message = Messages.internalServerError
            err_msg = None
        else:
            formatted_message = _format_error_message(error, message)
            err_msg = str(error) if error is not None else None

        return {
            "response_code": code_val,
            "success": False,
            "status_code": http_status,
            "message": formatted_message,
            "result": None,
            "error_message": err_msg,
            "error": formatted_message,
        }


class JSONResponse(DjangoJsonResponse):
    """JsonResponse supporting content=... and automatic status code mapping."""
    def __init__(self, content=None, data=None, status=None, **kwargs):
        payload = content if content is not None else data
        http_status = status
        if isinstance(payload, dict) and "status_code" in payload and http_status is None:
            http_status = payload["status_code"]
        super().__init__(data=payload, status=http_status or 200, **kwargs)


class Messages:
    # Common
    success = "Operation successful"
    failed = "Operation failed"
    internalServerError = "Internal server error"
    badRequest = "Bad request"
    unauthorized = "Unauthorized access"
    forbidden = "Forbidden access"
    notFound = "Resource not found"

    # Admin
    adminCreateSuccess = "Admin created successfully"
    adminCreateFailed = "Failed to create admin"
    adminStatsSuccess = "Admin statistics retrieved successfully"
    adminActivitySuccess = "Admin activity retrieved successfully"
    adminFeedbackSuccess = "Admin feedback retrieved successfully"
    adminUsersSuccess = "Users retrieved successfully"

    # Auth
    loginSuccess = "Logged in successfully"
    loginFailed = "Invalid credentials"
    registerSuccess = "Account created successfully"
    registerFailed = "Registration failed"
    refreshSuccess = "Token refreshed successfully"

    # Mailboxes
    mailboxListSuccess = "Mailboxes retrieved successfully"
    mailboxDetailSuccess = "Mailbox retrieved successfully"
    mailboxCreateSuccess = "Mailbox connected successfully"
    mailboxUpdateSuccess = "Mailbox updated successfully"
    mailboxDeleteSuccess = "Mailbox deleted successfully"

    # Emails
    emailListSuccess = "Emails retrieved successfully"
    emailDetailSuccess = "Email retrieved successfully"
    emailActionSuccess = "Email action completed successfully"
    emailActionFailed = "Failed to complete email action"

    # AI / Assistant
    assistantAskSuccess = "Assistant reply generated successfully"
    assistantChatSuccess = "Agent chat response generated successfully"
    threadSummarySuccess = "Thread summary generated successfully"
    instantRepliesSuccess = "Instant replies generated successfully"
    followUpsSuccess = "Follow-ups retrieved successfully"
    composeGenerateSuccess = "Draft generated successfully"
    composeRewriteSuccess = "Draft rewritten successfully"


messages = Messages()
