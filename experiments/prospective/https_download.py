# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fetch benchmark inputs over HTTPS, including redirects."""

from importlib import import_module
from urllib.parse import urljoin, urlsplit

requests = import_module("requests")


def request_https(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("expected HTTPS download")
    with requests.get(url, timeout=60, allow_redirects=False) as response:
        return response.status_code, response.headers.get("Location"), response.content


def follow_download(url):
    for _ in range(6):
        status, location, body = request_https(url)
        if status == 200:
            return body
        if status not in (301, 302, 303, 307, 308) or not location:
            raise OSError(f"download failed with HTTP {status}")
        url = urljoin(url, location)
    raise OSError("too many download redirects")


def download(url):
    for _ in range(4):
        try:
            return follow_download(url)
        except OSError:
            continue
    return follow_download(url)
