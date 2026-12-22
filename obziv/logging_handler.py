import logging
from typing import Optional
from .client import ObzivClient
from .decorators import current_trace_id, current_parent_span_id


class ObzivLogHandler(logging.Handler):
    """
    Python standard logging.Handler that ships structured logs to Obziv with automatic
    trace_id, span_id, file_path, line_number, and function_name correlation.
    """

    def __init__(self, level: int = logging.INFO, client: Optional[ObzivClient] = None):
        super().__init__(level)
        self._client = client

    def emit(self, record: logging.LogRecord) -> None:
        # Prevent infinite recursion on internal SDK or HTTP transport logs
        if record.name.startswith(("obziv", "urllib3", "requests")):
            return
        try:
            client = self._client or ObzivClient.get_instance()
            if not client or not client.api_key:
                return
            msg = self.format(record) if self.formatter else record.getMessage()
            attrs = {
                "logger.name": record.name,
                "process.id": record.process,
                "thread.name": record.threadName,
            }
            if record.exc_info and record.exc_info[1]:
                import traceback

                attrs["exception.type"] = type(record.exc_info[1]).__name__
                attrs["exception.message"] = str(record.exc_info[1])
                attrs["exception.stacktrace"] = "".join(traceback.format_exception(*record.exc_info))[-4000:]

            client.record_log(
                level=record.levelname,
                message=msg,
                logger_name=record.name,
                trace_id=current_trace_id.get(),
                span_id=current_parent_span_id.get(),
                file_path=record.pathname,
                line_number=record.lineno,
                function_name=record.funcName,
                attributes=attrs,
            )
        except Exception:
            self.handleError(record)
