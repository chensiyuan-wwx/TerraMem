"""Transport-only retry policy; never changes prompts, scores or cache identity."""
import re
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime


def describe_error(exc, api_key=''):
    status = getattr(exc, 'status_code', None)
    body = getattr(exc, 'body', None)
    error = body.get('error', body) if isinstance(body, dict) else {}
    error = error if isinstance(error, dict) else {}
    message = str(error.get('message') or str(exc))
    if api_key:
        message = message.replace(api_key, '[REDACTED]')
    message = re.sub(r'sk-[A-Za-z0-9_-]+', '[REDACTED]', message)
    code = str(error.get('code') or getattr(exc, 'code', '') or '')
    text = (code + ' ' + message).lower()
    terminal = status in (401, 403) or any(s in text for s in (
        'insufficient_quota', 'quota exhausted', 'quota has been exhausted',
        'insufficient balance', 'arrearage', '额度已用尽', '欠费'))
    transient = status == 429 or (isinstance(status, int) and status >= 500) or type(exc).__name__ in (
        'RateLimitError', 'APITimeoutError', 'APIConnectionError')
    headers = getattr(getattr(exc, 'response', None), 'headers', {})
    retry = headers.get('retry-after') if headers else None
    delay = None
    if retry:
        try:
            delay = max(0, float(retry))
        except ValueError:
            try:
                delay = max(0, (parsedate_to_datetime(retry)-datetime.now(timezone.utc)).total_seconds())
            except (ValueError, TypeError):
                pass
    return {'http_status':status, 'api_error_code':code, 'error_message':message[:2000],
            'terminal':terminal, 'transient':transient, 'retry_after_seconds':delay}


def retry_delay(info, attempt):
    return max(min(60 * 2**(attempt-1), 600), info['retry_after_seconds'] or 0)
