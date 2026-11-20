class ServiceError(Exception):
    def __init__(self, status_code: int, detail: str, code: str):
        self.status_code = status_code
        self.detail = detail
        self.code = code


class NotFoundError(ServiceError):
    def __init__(self, detail, code="NOT_FOUND"):
        super().__init__(404, detail, code)


class BadRequestError(ServiceError):
    def __init__(self, detail, code="BAD_REQUEST"):
        super().__init__(400, detail, code)
