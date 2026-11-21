"""Request routing in app/gemini.py: RPM overflow and daily-quota fallback. Label: mocked (fake SDK client)."""
import time

from google.genai import errors

from app import config, gemini


class FakeModels:
    def __init__(self, fail=None):
        self.calls, self.fail = [], fail or {}

    def generate_content(self, model, contents, config):
        self.calls.append(model)
        if model in self.fail:
            raise self.fail[model]
        class U:
            prompt_token_count = candidates_token_count = thoughts_token_count = total_token_count = 1
        class R:
            usage_metadata, text, parsed = U(), "{}", None
        return R()


class FakeClient:
    def __init__(self, models):
        self.models = models


def setup(monkeypatch, fail=None):
    fm = FakeModels(fail)
    monkeypatch.setattr(gemini, "_client", FakeClient(fm))
    monkeypatch.setattr(gemini, "_windows", gemini.defaultdict(gemini.deque))
    monkeypatch.setattr(gemini, "_exhausted", {})
    monkeypatch.setattr(gemini.time, "sleep", lambda s: None)
    return fm


CHAIN = ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.8-flash"]


def fill(model):
    now = time.monotonic()
    gemini._windows[model].extend([now] * config.RPM_CAPS[model])


def test_overflow_goes_to_the_other_high_quota_model_only_when_asked(monkeypatch):
    fm = setup(monkeypatch)
    fill("gemini-3.1-flash-lite")
    assert gemini.generate(["x"], models=CHAIN, spill=True).model == "gemini-3.5-flash-lite"
    assert gemini._order(CHAIN, spill=False)[0] == "gemini-3.1-flash-lite"      # reading waits for its own model
    fill("gemini-3.5-flash-lite")
    assert gemini._order(CHAIN, spill=True)[0] == "gemini-3.1-flash-lite"       # never spills to the 20/day model
    assert fm.calls == ["gemini-3.5-flash-lite"]


def test_daily_quota_moves_on_without_backoff_and_is_remembered(monkeypatch):
    err = errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                          "message": "Quota exceeded for metric: generate_content_free_tier_requests, "
                                                     "limit: 500, quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier"}})
    fm = setup(monkeypatch, fail={"gemini-3.1-flash-lite": err})
    assert gemini.generate(["x"], models=CHAIN).model == "gemini-3.5-flash-lite"
    assert fm.calls == ["gemini-3.1-flash-lite", "gemini-3.5-flash-lite"]     # no 5/15/45 s retries
    gemini.generate(["x"], models=CHAIN)
    assert fm.calls[-1] == "gemini-3.5-flash-lite"                             # skipped for the rest of the day


def test_per_minute_429_is_still_retried(monkeypatch):
    err = errors.APIError(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "per minute limit"}})
    fm = setup(monkeypatch, fail={"gemini-3.1-flash-lite": err})
    gemini.generate(["x"], models=CHAIN, max_retries=2)
    assert fm.calls.count("gemini-3.1-flash-lite") == 3
