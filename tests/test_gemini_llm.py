"""GeminiLLM: message conversion, response handling and error mapping. Offline (stubbed client)."""

import base64
from types import SimpleNamespace

import pytest
from google.genai import errors, types

from app.llm import GeminiLLM, LLMError, _to_gemini
from app.schemas import TurnCheck


class StubModels:
    def __init__(self, result):
        self.result = result
        self.calls = []

    def generate_content(self, *, model, contents, config):
        self.calls.append(SimpleNamespace(model=model, contents=contents, config=config))
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result


def make_llm(result) -> GeminiLLM:
    llm = object.__new__(GeminiLLM)  # skip __init__: no real client, no key needed
    llm._types, llm._errors = types, errors
    llm.client = SimpleNamespace(models=StubModels(result))
    return llm


def response(text="", finish="STOP", parts=None, block_reason=None):
    parts = parts if parts is not None else [types.Part(text=text)]
    return types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=finish)],
        prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason=block_reason) if block_reason else None,
    )


def api_error(code, status, message):
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"code": code, "status": status, "message": message}})


TURN_JSON = (
    '{"student_intent": "attempted_fix", "fix_status": "correct", "reached_final_answer": false,'
    ' "student_answer": [], "new_error_introduced": false, "new_error_description": "",'
    ' "understanding_evidence": "explained_why", "private_note_for_tutor": "", "next_focus_line_text": ""}'
)


# -- conversion ----------------------------------------------------------------


def test_converts_roles_images_and_lifts_system_messages():
    jpeg = b"\xff\xd8fake-jpeg"
    messages = [
        {"role": "user", "content": [
            {"type": "text", "text": "Photo 0:"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": base64.standard_b64encode(jpeg).decode()}},
        ]},
        {"role": "assistant", "content": "Which line?"},
        {"role": "user", "content": "<student_message>line 4</student_message>"},
        {"role": "user", "content": "(The student is waiting.)"},
        {"role": "system", "content": "Move: FOCUS"},
    ]
    contents, extra = _to_gemini(messages, types)
    assert [c.role for c in contents] == ["user", "model", "user"]  # consecutive user turns merged
    assert contents[0].parts[1].inline_data.data == jpeg
    assert contents[0].parts[1].inline_data.mime_type == "image/jpeg"
    assert len(contents[2].parts) == 2
    assert extra == ["Move: FOCUS"]  # never sent as a user turn


def test_unknown_block_type_is_rejected():
    with pytest.raises(ValueError):
        _to_gemini([{"role": "user", "content": [{"type": "audio"}]}], types)


def test_text_call_puts_turn_instructions_in_system_and_sets_thinking():
    llm = make_llm(response("What is -b when b = -5?"))
    out = llm.text(system="SYS", messages=[{"role": "user", "content": "hi"}, {"role": "system", "content": "TURN"}],
                   model="gemini-3.5-flash", effort="low", timeout=30)
    assert out == "What is -b when b = -5?"
    cfg = llm.client.models.calls[0].config
    assert cfg.system_instruction == "SYS\n\nTURN"
    assert cfg.thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert cfg.http_options.timeout == 30000


def test_gemini_2_models_use_a_thinking_budget():
    llm = make_llm(response("ok"))
    llm.text(system="S", messages=[{"role": "user", "content": "hi"}], model="gemini-2.5-flash", effort="high")
    cfg = llm.client.models.calls[0].config
    assert cfg.thinking_config.thinking_budget == 16384 and cfg.thinking_config.thinking_level is None


def test_thought_parts_are_not_returned():
    llm = make_llm(response(parts=[types.Part(text="secret reasoning", thought=True), types.Part(text="Visible.")]))
    assert llm.text(system="S", messages=[{"role": "user", "content": "hi"}], model="gemini-2.5-flash") == "Visible."


# -- structured output -----------------------------------------------------------


def test_parse_validates_json_against_the_schema():
    llm = make_llm(response(TURN_JSON))
    out = llm.parse(system="S", messages=[{"role": "user", "content": "x"}], output_model=TurnCheck, model="gemini-2.5-flash")
    assert isinstance(out, TurnCheck) and out.fix_status == "correct"
    cfg = llm.client.models.calls[0].config
    assert cfg.response_mime_type == "application/json"
    assert cfg.response_json_schema == TurnCheck.model_json_schema()


def test_parse_rejects_json_that_does_not_match_the_schema():
    llm = make_llm(response('{"fix_status": "banana"}'))
    with pytest.raises(LLMError) as e:
        llm.parse(system="S", messages=[{"role": "user", "content": "x"}], output_model=TurnCheck, model="gemini-2.5-flash")
    assert e.value.status == 502


# -- response problems -------------------------------------------------------------


@pytest.mark.parametrize(
    "resp, status",
    [
        (response("partial", finish="MAX_TOKENS"), 502),
        (response("", finish="SAFETY"), 422),
        (response("", finish="RECITATION"), 422),
        (response("", block_reason="PROHIBITED_CONTENT"), 422),
        (response(""), 502),  # empty reply
        (types.GenerateContentResponse(candidates=[]), 502),
    ],
)
def test_bad_responses_become_llm_errors(resp, status):
    with pytest.raises(LLMError) as e:
        make_llm(resp).text(system="S", messages=[{"role": "user", "content": "hi"}], model="gemini-2.5-flash")
    assert e.value.status == status


# -- API errors ----------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc, status",
    [
        (api_error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."), 503),
        (api_error(403, "PERMISSION_DENIED", "denied"), 503),
        (api_error(404, "NOT_FOUND", "model is no longer available"), 503),
        (api_error(429, "RESOURCE_EXHAUSTED", "quota"), 429),
        (api_error(400, "INVALID_ARGUMENT", "image too large"), 400),
        (api_error(503, "UNAVAILABLE", "high demand"), 503),
        (api_error(504, "DEADLINE_EXCEEDED", "deadline"), 504),
        (api_error(500, "INTERNAL", "boom"), 502),
    ],
)
def test_api_errors_map_to_student_safe_messages(exc, status):
    with pytest.raises(LLMError) as e:
        make_llm(exc).text(system="S", messages=[{"role": "user", "content": "hi"}], model="gemini-2.5-flash")
    assert e.value.status == status
    assert "API key" not in e.value.user_message  # internals never reach the student


def test_transport_timeout_maps_to_504():
    class ReadTimeout(Exception):
        pass

    with pytest.raises(LLMError) as e:
        make_llm(ReadTimeout("slow")).text(system="S", messages=[{"role": "user", "content": "hi"}], model="gemini-2.5-flash")
    assert e.value.status == 504


# -- startup setup check (uses model lookup, no generation quota) -----------------------


def _llm_with_get(behaviour):
    llm = make_llm(None)

    def get(*, model, config=None):
        if isinstance(behaviour, BaseException):
            raise behaviour
        return SimpleNamespace(name=model)

    llm.client.models.get = get
    return llm


def test_setup_check_passes_for_a_good_key():
    assert _llm_with_get(None).check_setup(["gemini-3.5-flash-lite"]) is None


@pytest.mark.parametrize("exc", [
    api_error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."),
    api_error(403, "PERMISSION_DENIED", "denied"),
    api_error(404, "NOT_FOUND", "models/gemini-9 is not found"),
])
def test_setup_check_reports_a_rejected_key_or_model(exc):
    assert _llm_with_get(exc).check_setup(["gemini-9"])


@pytest.mark.parametrize("exc", [api_error(503, "UNAVAILABLE", "high demand"), ConnectionError("offline")])
def test_setup_check_does_not_block_on_network_trouble(exc):
    assert _llm_with_get(exc).check_setup(["gemini-3.5-flash-lite"]) is None
