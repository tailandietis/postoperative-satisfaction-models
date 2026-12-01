import json
import math
from pathlib import Path
from wsgiref.simple_server import make_server

import joblib
import pandas as pd
import sklearn


def create_app(model_path=Path(__file__).with_name("models.joblib")):
    bundle = joblib.load(model_path)
    if bundle["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(f"Требуется scikit-learn=={bundle['sklearn_version']}")
    specs, models = bundle["specs"], bundle["models"]

    def respond(start_response, status, payload):
        data = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        start_response(status, [("Content-Type", "application/json; charset=utf-8"),
                                ("Content-Length", str(len(data))), ("Cache-Control", "no-store")])
        return [data]

    def app(environ, start_response):
        route = environ["PATH_INFO"], environ["REQUEST_METHOD"]
        if route == ("/api/models", "GET"):
            return respond(start_response, "200 OK", {
                "operations": {key: {"name": spec["name"], "fields": spec["fields"],
                                     "models": list(models[key])} for key, spec in specs.items()},
                "positive_class": 1, "threshold": 0.5,
            })
        if route != ("/api/predict", "POST"):
            return respond(start_response, "404 Not Found", {"error": "Маршрут не найден."})
        try:
            length = int(environ.get("CONTENT_LENGTH") or "0")
            if not 0 < length <= 8192:
                raise ValueError("Недопустимый размер запроса.")
            body = json.loads(environ["wsgi.input"].read(length))
            if not isinstance(body, dict) or set(body) != {"operation", "model", "features"}:
                raise ValueError("Требуются поля operation, model и features.")
            operation, key, features = body["operation"], body["model"], body["features"]
            if type(operation) is not int or operation not in specs:
                raise ValueError("operation должен быть целым числом 0 или 1.")
            if not isinstance(key, str) or key not in models[operation]:
                raise ValueError("Неизвестная модель.")
            spec = specs[operation]
            if not isinstance(features, dict) or set(features) != set(spec["fields"]):
                raise ValueError("Признаки: " + ", ".join(spec["fields"]))
            values = [features[field] for field in spec["fields"]]
            if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
                raise ValueError("Признаки должны быть конечными числами.")
            if values[2] not in (0, 1) or values[1] < 0 or (operation == 0 and values[0] <= 0):
                raise ValueError("Генотип должен быть 0/1, скорость неотрицательной, длина положительной.")
        except (ValueError, OverflowError) as error:
            return respond(start_response, "400 Bad Request", {"error": str(error)})

        X = pd.DataFrame([values], columns=spec["columns"])
        try:
            probability = float(models[operation][key].predict_proba(X)[0, 1])
        except (ValueError, OverflowError):
            return respond(start_response, "400 Bad Request", {"error": "Значения вне числового диапазона модели."})
        return respond(start_response, "200 OK", {"operation": operation, "model": key,
                       "probability_satisfied": probability, "predicted_class": int(probability >= 0.5),
                       "threshold": 0.5})

    return app


if __name__ == "__main__":
    with make_server("127.0.0.1", 8000, create_app()) as server:
        print("http://127.0.0.1:8000")
        server.serve_forever()
