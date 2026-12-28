from src.utils.validators import validate_api_key

def test_missing_api_key_message():
    assert validate_api_key("") is False
    assert validate_api_key("example-key") is True
