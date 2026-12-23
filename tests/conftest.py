import os
import pytest
from eduaccess.data import make_synthetic
from eduaccess.train import train


@pytest.fixture(scope="session")
def workspace(tmp_path_factory):
    root = tmp_path_factory.mktemp("eduaccess")
    make_synthetic(root / "data", n=800)
    uri = f"sqlite:///{root / 'mlflow.db'}"
    metrics = train(root / "data", root / "models", tracking_uri=uri)
    os.environ["MODEL_DIR"] = str(root / "models")
    os.environ.pop("MODEL_URI", None)
    return {"data": root / "data", "metrics": metrics, "uri": uri, "models": root / "models"}
