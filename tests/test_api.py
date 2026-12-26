from fastapi.testclient import TestClient 
from main import app

client = TestClient(app)


def test_home():
    response = client.get("/")

    assert response.status_code == 200

    assert response.json() == {
        "message": "Welcome to Predictive Maintenance API"
    }

def test_predict_valid_machine():
    machine_data = {
        "Type": "L",
        "air_temperature": 300.5,
        "process_temperature": 310.2,
        "rotational_speed": 1450,
        "torque": 52,
        "tool_wear": 150
    }

    response = client.post("/predict", json=machine_data)

    assert response.status_code == 200

    result = response.json()

    assert result["prediction"] in [0, 1]
    assert result["status"] in [
        "Potential machine failure",
        "No machine failure predicted"
    ]
    assert 0 <= result["failure_probability"] <= 1

def test_predict_invalid_machine_type():
    machine_data = {
        "Type": "X",
        "air_temperature": 300.5,
        "process_temperature": 310.2,
        "rotational_speed": 1450,
        "torque": 52,
        "tool_wear": 150
    }

    response = client.post("/predict", json=machine_data)

    assert response.status_code == 422


def test_predict_negative_rotational_speed():
    machine_data = {
        "Type": "L",
        "air_temperature": 300.5,
        "process_temperature": 310.2,
        "rotational_speed": -1450,
        "torque": 52,
        "tool_wear": 150
    }

    response = client.post("/predict", json=machine_data)

    assert response.status_code == 422


def test_predict_excessive_tool_wear():
    machine_data = {
        "Type": "L",
        "air_temperature": 300.5,
        "process_temperature": 310.2,
        "rotational_speed": 1450,
        "torque": 52,
        "tool_wear": 350
    }

    response = client.post("/predict", json=machine_data)

    assert response.status_code == 422
