from src.middleware.request_context import RequestContextMiddleware


def register_middlewares(app):
    app.add_middleware(RequestContextMiddleware)
