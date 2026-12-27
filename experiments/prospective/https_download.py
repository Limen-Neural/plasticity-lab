# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fetch benchmark inputs over HTTPS, including redirects."""

from http.client import HTTPSConnection, HTTPException
from urllib.parse import urljoin, urlsplit


def request_https(url):
    parts = urlsplit(url)
    if parts.scheme != "https" or not parts.hostname:
        raise ValueError("expected HTTPS download")
    connection = HTTPSConnection(parts.hostname, parts.port, timeout=60)
    try:
        target = parts.path + ("?" + parts.query if parts.query else "")
        connection.request("GET", target)
        response = connection.getresponse()
        return response.status, response.getheader("Location"), response.read()
    finally:
        connection.close()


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
        except (OSError, HTTPException):
            continue
    return follow_download(url)
