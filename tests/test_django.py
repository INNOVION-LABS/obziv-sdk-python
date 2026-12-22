from unittest.mock import MagicMock
from obziv.contrib.django import ObzivMiddleware
from obziv.client import ObzivClient


def test_django_middleware():
    client = ObzivClient.get_instance()
    client.api_key = "obz_live_django_test"
    recorded = []
    client.record_span = lambda trace_id, span: recorded.append((trace_id, span))

    def fake_view(request):
        response = MagicMock()
        response.status_code = 200
        return response

    middleware = ObzivMiddleware(fake_view)

    request = MagicMock()
    request.method = "GET"
    request.path = "/api/v1/health"
    request.headers = {"X-Trace-ID": "trc_django_123", "User-Agent": "pytest"}

    # Process view hook
    middleware.process_view(request, fake_view, (), {})
    assert request._obziv_view_func is fake_view

    # Execute middleware
    response = middleware(request)
    assert response.status_code == 200

    assert len(recorded) == 1
    trace_id, span = recorded[0]
    assert trace_id == "trc_django_123"
    assert span["name"] == "GET /api/v1/health"
    assert span["status_code"] == "OK"
    assert span["attributes"]["http.method"] == "GET"
    assert span["attributes"]["http.status_code"] == 200


def test_django_middleware_requires_settings_obziv():
    import pytest
    from django.conf import settings as django_settings
    from django.core.exceptions import ImproperlyConfigured
    from unittest.mock import patch
    from obziv.contrib.django import _extract_client_ip

    # Strict validation when Django settings are configured without OBZIV
    fake_settings = MagicMock(spec=["configured"])
    fake_settings.configured = True
    with patch("django.conf.settings", fake_settings):
        with pytest.raises(ImproperlyConfigured, match="OBZIV"):
            ObzivMiddleware(lambda r: None)

    # Strict validation when API_KEY is empty and ENABLED is not False
    fake_empty = MagicMock()
    fake_empty.configured = True
    fake_empty.OBZIV = {"API_KEY": ""}
    with patch("django.conf.settings", fake_empty):
        with pytest.raises(ImproperlyConfigured, match="API_KEY"):
            ObzivMiddleware(lambda r: None)

    # Explicit ENABLED=False allows test environments without an API key
    fake_disabled = MagicMock()
    fake_disabled.configured = True
    fake_disabled.OBZIV = {"API_KEY": "", "ENABLED": False}
    with patch("django.conf.settings", fake_disabled):
        mw = ObzivMiddleware(lambda r: None)
        assert mw._enabled is False

    # _extract_client_ip prefers public IP over proxy private IP
    req = MagicMock()
    req.META = {
        "HTTP_X_REAL_IP": "10.0.1.5",
        "HTTP_X_FORWARDED_FOR": "10.0.1.2, 159.195.42.80",
        "REMOTE_ADDR": "127.0.0.1",
    }
    assert _extract_client_ip(req) == "159.195.42.80"

