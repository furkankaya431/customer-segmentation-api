from flask import Flask
from flasgger import Swagger

from app.main import register_routes


def create_app() -> Flask:
    app = Flask(__name__)
    app.config["SWAGGER"] = {
        "title": "Customer Segmentation API",
        "uiversion": 3,
        "specs_route": "/docs",
    }
    Swagger(app)
    register_routes(app)
    return app