"""Domain exceptions. The API layer maps them to RFC 7807 problem+json."""


class AppError(Exception):
    status = 500
    slug = "internal"
    title = "Internal error"

    def __init__(self, detail: str = "", errors: list[dict] | None = None):
        super().__init__(detail or self.title)
        self.detail = detail or self.title
        self.errors = errors or []


class NotFoundError(AppError):
    status, slug, title = 404, "not-found", "Not found"


class ConflictError(AppError):
    status, slug, title = 409, "conflict", "State conflict"


class InvalidStateTransition(ConflictError):
    slug, title = "invalid-state-transition", "Invalid state transition"


class ValidationFailed(AppError):
    status, slug, title = 422, "validation", "Validation failed"


class UnauthorizedError(AppError):
    status, slug, title = 401, "unauthorized", "Authentication failed"


class ForbiddenError(AppError):
    status, slug, title = 403, "forbidden", "Forbidden"


class PayloadTooLargeError(AppError):
    status, slug, title = 413, "payload-too-large", "File too large"


class UnsupportedMediaError(AppError):
    status, slug, title = 415, "unsupported-media-type", "Unsupported file type"


class ServiceUnavailableError(AppError):
    status, slug, title = 503, "service-unavailable", "Service unavailable"
