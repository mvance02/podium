"""Patient field validation mirrors the API's documented formats."""

from datetime import date

from app.tools import validate_patient_fields

TODAY = date(2026, 12, 15)


def test_valid_fields_pass() -> None:
    payload = {"date_of_birth": "2003-06-03", "phone": "303-555-0142", "email": "a@b.com"}
    assert validate_patient_fields(payload, TODAY) == {}


def test_malformed_values_are_reported_not_corrected() -> None:
    payload = {"date_of_birth": "203-06-03", "phone": "123-123-123", "email": "nope",
               "emergency_contact_phone": "3035550142"}
    errors = validate_patient_fields(payload, TODAY)
    assert set(errors) == {"date_of_birth", "phone", "email", "emergency_contact_phone"}


def test_impossible_and_future_dates_rejected() -> None:
    assert "date_of_birth" in validate_patient_fields({"date_of_birth": "1990-02-30"}, TODAY)
    assert "date_of_birth" in validate_patient_fields({"date_of_birth": "2030-01-01"}, TODAY)
    assert "date_of_birth" in validate_patient_fields({"date_of_birth": "1850-01-01"}, TODAY)
