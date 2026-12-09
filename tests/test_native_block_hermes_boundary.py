"""Hermes must receive native-tool errors even if the provider already sent prose."""
import pytest
from unittest.mock import patch

from test_native_block_retry import (
    MESSAGES, MODEL, TOOLS, _blocked, _proc,
    AntigravityClient, NativeToolProtocolError, NativeToolRetryRequired,
)


@pytest.mark.parametrize('corrective_attempt', [False, True], ids=['retry', 'fallback'])
def test_native_block_after_visible_text(monkeypatch, corrective_attempt):
    # Import the host under pytest's disposable home without provisioning it.
    monkeypatch.setenv('HERMES_DISABLE_LAZY_INSTALLS', '1')
    monkeypatch.delenv('ANTIGRAVITY_BUFFER_TOOL_TURNS', raising=False)
    from run_agent import AIAgent
    from agent.error_classifier import classify_api_error
    from conftest import PLUGIN
    from providers import register_provider

    register_provider(PLUGIN.antigravity_profile)

    provider = 'antigravity-subscription-directsdk'
    agent = AIAgent(model=MODEL, api_key='test-key', base_url='https://example.invalid/v1',
                     quiet_mode=True, skip_context_files=True, skip_memory=True)
    monkeypatch.setattr(agent, 'provider', provider)
    delivered = []
    monkeypatch.setattr(agent, 'stream_delta_callback', delivered.append)
    monkeypatch.setattr(agent, '_close_request_openai_client', lambda *a, **k: None)
    monkeypatch.setattr(agent, '_abort_request_openai_client', lambda *a, **k: None)
    monkeypatch.setenv('HERMES_STREAM_RETRIES', '0')
    # Exercise the stale-stream signal too: it must not count as delivery.
    monkeypatch.setattr('stream._BUFFER_PROGRESS_INTERVAL_SECONDS', 0, raising=False)
    monkeypatch.setattr('client.is_authenticated', lambda *a, **k: True)
    monkeypatch.setattr('client.resolve_agy_command', lambda *a, **k: 'agy')
    monkeypatch.setattr('process.resolve_real_token_path', lambda *a, **k: None)
    monkeypatch.setattr('process._link_macos_keychains', lambda *a, **k: None)

    request = dict(model=MODEL, messages=MESSAGES, tools=TOOLS)
    prefix = 'I am checking the files.'
    with AntigravityClient() as client:
        client._resolve_model_and_effort(MODEL, None)
        client._agent_args()
        monkeypatch.setattr(agent, '_create_request_openai_client', lambda **kw: client)
        first = _proc(_blocked('first', prefix=prefix))
        second = _proc(_blocked('second', 'terminal', prefix=prefix))
        with patch('subprocess.Popen', side_effect=[first, second]) as popen:
            if corrective_attempt:
                # Establish the corrective-attempt state without passing through
                # Hermes, so the second boundary failure is independently observable.
                with pytest.raises(NativeToolRetryRequired):
                    client.chat.completions.create(**request, stream=False)
            with pytest.raises(NativeToolProtocolError) as caught:
                agent._interruptible_streaming_api_call(request)
            error = caught.value
            assert type(error) is (NativeToolProtocolError if corrective_attempt else NativeToolRetryRequired)
            verdict = classify_api_error(error, provider=provider)
            assert verdict.should_fallback is corrective_attempt
            assert verdict.retryable is not corrective_attempt
            assert delivered == []
            assert popen.call_count == (2 if corrective_attempt else 1)
            if corrective_attempt:
                assert '--conversation' not in popen.call_args.args[0]
                assert '[HOST]' in second.stdin.write.call_args.args[0]
