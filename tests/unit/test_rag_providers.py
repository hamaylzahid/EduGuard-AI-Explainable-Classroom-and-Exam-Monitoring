from backend.rag.providers import GenerationResult, LLMProvider, ProviderManager


class FakeProvider(LLMProvider):
    def __init__(self, name, configured=True, should_fail=False, response="ok"):
        self.name = name
        self._configured = configured
        self._should_fail = should_fail
        self._response = response

    def is_configured(self):
        return self._configured

    def generate(self, prompt, timeout_seconds):
        if self._should_fail:
            raise RuntimeError(f"{self.name} simulated failure")
        return self._response


def test_primary_success_short_circuits():
    gemini = FakeProvider("gemini", response="from gemini")
    groq = FakeProvider("groq", response="from groq")
    llama = FakeProvider("llama", response="from llama")
    manager = ProviderManager([gemini, groq, llama], timeout_seconds=5)

    result = manager.generate("prompt")
    assert result.status == "OK"
    assert result.final_provider == "gemini"
    assert result.text == "from gemini"
    assert len(result.attempts) == 1


def test_fallback_order_gemini_then_groq_then_llama():
    gemini = FakeProvider("gemini", should_fail=True)
    groq = FakeProvider("groq", should_fail=True)
    llama = FakeProvider("llama", response="from llama")
    manager = ProviderManager([gemini, groq, llama], timeout_seconds=5)

    result = manager.generate("prompt")
    assert result.status == "OK"
    assert result.final_provider == "llama"
    provider_order = [a.provider_name for a in result.attempts]
    assert provider_order == ["gemini", "groq", "llama"]


def test_all_providers_fail_returns_llm_unavailable_not_crash():
    gemini = FakeProvider("gemini", should_fail=True)
    groq = FakeProvider("groq", should_fail=True)
    llama = FakeProvider("llama", should_fail=True)
    manager = ProviderManager([gemini, groq, llama], timeout_seconds=5)

    result = manager.generate("prompt")
    assert result.status == "LLM_UNAVAILABLE"
    assert result.text is None
    assert result.final_provider is None
    assert len(result.attempts) == 3


def test_unconfigured_provider_skipped_without_crashing():
    gemini = FakeProvider("gemini", configured=False)
    groq = FakeProvider("groq", response="from groq")
    llama = FakeProvider("llama", response="from llama")
    manager = ProviderManager([gemini, groq, llama], timeout_seconds=5)

    result = manager.generate("prompt")
    assert result.final_provider == "groq"
    assert result.attempts[0].failure_reason == "not_configured"
