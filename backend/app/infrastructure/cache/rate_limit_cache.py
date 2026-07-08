"""
Rate limit cache and backoff management.
Caches API request timestamps to respect third-party rate limit headers and rules.
"""
import time
from typing import Dict


class RateLimitCache:
    """
    Tracks and delays external API requests to prevent HTTP 429 Too Many Requests.
    """
    def __init__(self):
        self._last_request_times: Dict[str, float] = {}

    def throttle(self, service_name: str, min_delay_seconds: float):
        """
        Blocks the execution thread if the minimum delay since the last call is not met.
        """
        now = time.time()
        last_time = self._last_request_times.get(service_name, 0.0)
        elapsed = now - last_time

        if elapsed < min_delay_seconds:
            sleep_time = min_delay_seconds - elapsed
            time.sleep(sleep_time)

        self._last_request_times[service_name] = time.time()
