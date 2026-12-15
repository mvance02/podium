"""Patient field validation mirrors the API's documented formats."""

from datetime import date

from app.tools import validate_patient_fields

TODAY = date(2026, 12, 15)


RETURNING = {"status": "returning", "first_name": "Matt", "last_name": "Vance", "date_of_birth": "2003-06-03",
             "phone": "303-555-0142", "email": "a@b.com"}
NEW_EXTRAS = {"address_line1": "1 Main St", "city": "Denver", "state": "CO", "zip": "80202",
              "emergency_contact_name": "Sam Vance", "emergency_contact_phone": "303-555-0100"}


def test_complete_records_pass() -> None:
    assert validate_patient_fields(RETURNING, TODAY) == {}
    assert validate_patient_fields({**RETURNING, **NEW_EXTRAS, "status": "new"}, TODAY) == {}


def test_missing_required_fields_reported_by_status() -> None:
    assert set(validate_patient_fields({**RETURNING, "email": ""}, TODAY)) == {"email"}
    assert set(validate_patient_fields({**RETURNING, "status": "new"}, TODAY)) == set(NEW_EXTRAS)


def test_malformed_values_are_reported_not_corrected() -> None:
    payload = {**RETURNING, "date_of_birth": "203-06-03", "phone": "123-123-123", "email": "nope",
               "emergency_contact_phone": "3035550142"}
    errors = validate_patient_fields(payload, TODAY)
    assert set(errors) == {"date_of_birth", "phone", "email", "emergency_contact_phone"}


def test_impossible_and_future_dates_rejected() -> None:
    for dob in ("1990-02-30", "2030-01-01", "1850-01-01"):
        assert set(validate_patient_fields({**RETURNING, "date_of_birth": dob}, TODAY)) == {"date_of_birth"}
