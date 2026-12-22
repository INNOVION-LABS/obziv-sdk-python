import pytest
from unittest.mock import MagicMock
from celery import Celery
from celery import signals
from obziv.client import ObzivClient
from obziv.contrib.celery import init_celery


def test_celery_task_instrumentation():
    # Save original instance
    orig_instance = ObzivClient.get_instance()
    try:
        mock_client = MagicMock(spec=ObzivClient)
        mock_client.service_name = "celery-test"
        mock_client.api_key = "obz_test_key"
        ObzivClient.set_instance(mock_client)

        app = Celery("test_app", broker="memory://")
        init_celery(app)

        @app.task(name="test_worker.process_embedding")
        def process_embedding(text):
            return f"embedded: {text}"

        # Use Celery's push_request context to provide task request headers
        process_embedding.push_request(headers={"X-Trace-ID": "tr_celery_abc123"})
        try:
            signals.task_prerun.send(
                sender=process_embedding,
                task_id="task-uuid-999",
                task=process_embedding,
                args=("sample text",),
                kwargs={},
            )

            signals.task_postrun.send(
                sender=process_embedding,
                task_id="task-uuid-999",
                task=process_embedding,
                retval="embedded: sample text",
                state="SUCCESS",
            )
        finally:
            process_embedding.pop_request()

        # Verify send_span was called
        assert mock_client.send_span.called
        span = mock_client.send_span.call_args[0][0]
        assert span["trace_id"] == "tr_celery_abc123"
        assert span["name"] == "celery.test_worker.process_embedding"
        assert span["kind"] == "task"
        assert span["status_code"] == "OK"
        assert span["attributes"]["celery.task_id"] == "task-uuid-999"
    finally:
        ObzivClient.set_instance(orig_instance)
