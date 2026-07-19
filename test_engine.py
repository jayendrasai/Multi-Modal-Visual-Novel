"""Unit tests for Visual Novel narrative engine core components."""

import io
import json
import pytest
from unittest.mock import MagicMock, patch
import PIL.Image
import requests

from engine import (
    clean_json_string,
    validate_story_schema,
    parse_and_validate_story_response,
    fetch_story_image,
    generate_audio_narrative,
    JSONValidationError
)


def test_clean_json_string_with_markdown():
    """Test that clean_json_string correctly extracts JSON from Markdown blocks."""
    markdown_str = """
    ```json
    {
        "story_text": "Sample story.",
        "image_prompt": "Sample image prompt",
        "options": ["Option 1", "Option 2"]
    }
    ```
    """
    cleaned = clean_json_string(markdown_str)
    parsed = json.loads(cleaned)
    assert parsed["story_text"] == "Sample story."
    assert parsed["image_prompt"] == "Sample image prompt"
    assert parsed["options"] == ["Option 1", "Option 2"]


def test_clean_json_string_without_markdown():
    """Test that clean_json_string handles standard JSON strings directly."""
    standard_str = '{"story_text": "Text", "image_prompt": "Prompt", "options": ["Opt1", "Opt2"]}'
    cleaned = clean_json_string(standard_str)
    assert cleaned == standard_str


def test_clean_json_string_empty():
    """Test that clean_json_string handles empty or None strings gracefully."""
    assert clean_json_string("") == ""


def test_validate_story_schema_success():
    """Test that validate_story_schema passes correct data shapes."""
    valid_data = {
        "story_text": "Once upon a time in space.",
        "image_prompt": "A digital art view of a spaceship.",
        "options": ["Fight the alien", "Run away"]
    }
    result = validate_story_schema(valid_data)
    assert result["story_text"] == "Once upon a time in space."
    assert result["options"] == ["Fight the alien", "Run away"]


def test_validate_story_schema_missing_keys():
    """Test validation failure when keys are missing."""
    invalid_data = {
        "story_text": "Missing options and image_prompt."
    }
    with pytest.raises(JSONValidationError) as excinfo:
        validate_story_schema(invalid_data)
    assert "Missing required keys" in str(excinfo.value)


def test_validate_story_schema_wrong_types():
    """Test validation failure when types are incorrect."""
    invalid_data = {
        "story_text": 12345,  # Should be string
        "image_prompt": "Prompt",
        "options": ["Option 1", "Option 2"]
    }
    with pytest.raises(JSONValidationError) as excinfo:
        validate_story_schema(invalid_data)
    assert "must be a non-empty string" in str(excinfo.value)


def test_validate_story_schema_invalid_options_count():
    """Test validation failure when option count is not 2 or 3."""
    invalid_data = {
        "story_text": "Story text",
        "image_prompt": "Prompt",
        "options": ["Only 1 option"]
    }
    with pytest.raises(JSONValidationError) as excinfo:
        validate_story_schema(invalid_data)
    assert "must contain 2 or 3 items" in str(excinfo.value)


def test_parse_and_validate_story_response_malformed_json():
    """Test parsing logic raises JSONValidationError on malformed JSON."""
    malformed = "{story_text: 'Missing quotes and invalid'}"
    with pytest.raises(JSONValidationError) as excinfo:
        parse_and_validate_story_response(malformed)
    assert "Failed to decode JSON" in str(excinfo.value)


@patch("requests.get")
def test_fetch_story_image_success(mock_get):
    """Test fetch_story_image returns PIL.Image when requests succeeds."""
    # Create a small dummy image in memory
    img = PIL.Image.new("RGB", (10, 10), color="red")
    img_bytes = io.BytesIO()
    img.save(img_bytes, format="PNG")
    img_bytes.seek(0)

    # Configure mock
    mock_response = MagicMock()
    mock_response.content = img_bytes.read()
    mock_response.status_code = 200
    mock_get.return_value = mock_response

    result = fetch_story_image("red background")
    assert isinstance(result, PIL.Image.Image)
    assert result.size == (10, 10)


@patch("requests.get")
def test_fetch_story_image_failure(mock_get):
    """Test fetch_story_image returns None when request fails."""
    mock_get.side_effect = requests.RequestException("Timeout")
    result = fetch_story_image("broken prompt")
    assert result is None


@patch("engine.gTTS")
def test_generate_audio_narrative_success(mock_gtts_class):
    """Test generate_audio_narrative returns bytes when successful."""
    # Configure mock gTTS object
    mock_gtts_instance = MagicMock()
    
    # Mock write_to_fp to write fake bytes to the stream
    def mock_write(fp):
        fp.write(b"fake mp3 audio data")
    mock_gtts_instance.write_to_fp.side_effect = mock_write
    mock_gtts_class.return_value = mock_gtts_instance

    audio_bytes = generate_audio_narrative("Hello world")
    assert audio_bytes == b"fake mp3 audio data"
    mock_gtts_class.assert_called_once_with(text="Hello world", lang="en")


@patch("engine.gTTS")
def test_generate_audio_narrative_failure(mock_gtts_class):
    """Test generate_audio_narrative returns None on gTTS failure."""
    mock_gtts_class.side_effect = Exception("gTTS API error")
    audio_bytes = generate_audio_narrative("Hello world")
    assert audio_bytes is None


def test_narrative_engine_initialization():
    """Test that NarrativeEngine sets configuration values correctly."""
    from engine import NarrativeEngine
    engine = NarrativeEngine(api_key="fake_key", model_name="google/gemini-2.0-flash-exp:free", api_url="https://fake-url")
    assert engine.api_key == "fake_key"
    assert engine.model_name == "google/gemini-2.0-flash-exp:free"
    assert engine.api_url == "https://fake-url"


def test_narrative_engine_initialization_defaults():
    """Test that NarrativeEngine sets default values correctly."""
    from engine import NarrativeEngine
    engine = NarrativeEngine(api_key="fake_key")
    assert engine.api_key == "fake_key"
    assert engine.model_name == "google/gemma-4-26b-a4b-it:free"
    assert engine.api_url == "https://openrouter.ai/api/v1/chat/completions"


@patch("requests.post")
def test_narrative_engine_send_message_success(mock_post):
    """Test that send_message successfully communicates with OpenRouter and returns validated schema."""
    from engine import NarrativeEngine
    
    # Configure mock response
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [
            {
                "message": {
                    "content": '{"story_text": "A new chapter starts.", "image_prompt": "Cinematic view", "options": ["Proceed", "Stop"]}'
                }
            }
        ]
    }
    mock_post.return_value = mock_response

    engine = NarrativeEngine(api_key="fake_key")
    chat = engine.start_chat_session()
    
    result = engine.send_message(chat, "Hello")
    assert result["story_text"] == "A new chapter starts."
    assert result["options"] == ["Proceed", "Stop"]
    assert len(chat.history) == 2
    assert chat.history[0]["role"] == "user"
    assert chat.history[1]["role"] == "assistant"


@patch("requests.post")
def test_narrative_engine_send_message_api_error(mock_post):
    """Test send_message handles connection failures/status errors by raising GeminiAPIError."""
    from engine import NarrativeEngine, GeminiAPIError
    mock_post.side_effect = requests.RequestException("API connection timeout")

    engine = NarrativeEngine(api_key="fake_key")
    chat = engine.start_chat_session()
    
    with pytest.raises(GeminiAPIError) as excinfo:
        engine.send_message(chat, "Hello")
    assert "OpenRouter API request failed" in str(excinfo.value)
    # The failed user message should be popped out of history
    assert len(chat.history) == 0

