from app.services.solar.rules import best_label, is_fault, severity_for


def test_temperature_alone_is_a_fault():
    assert is_fault(None, 10.0)
    assert not is_fault({"No-Anomaly": 0.9, "Cell": 0.1}, 3.0)
    assert is_fault({"No-Anomaly": 0.2, "Cell": 0.8}, 3.0)


def test_severity_bands():
    assert severity_for(21) == "high"
    assert severity_for(10) == "medium"
    assert severity_for(4) == "low"


def test_label_skips_no_anomaly():
    label, score = best_label({"No-Anomaly": 0.1, "Cell": 0.7, "Diode": 0.2})
    assert label == "Cell"
    assert score == 0.7
    assert best_label(None) == (None, None)
