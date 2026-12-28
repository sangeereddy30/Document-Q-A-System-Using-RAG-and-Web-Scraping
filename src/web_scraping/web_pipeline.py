
"""Discover public webpages, extract readable content, chunk and retrieve web passages."""

from __future__ import annotations

import ipaddress
import re
import socket
from urllib.parse import urljoin, urlparse

import numpy as np


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEFAULT_TIMEOUT = 20
MAX_REDIRECTS = 5
MAX_DOWNLOAD_SIZE = 5 * 1024 * 1024  # 5 MB
MIN_CONTENT_LENGTH = 200


# --------------------------------------------------
# URL EXTRACTION
# --------------------------------------------------

def extract_urls(text: str) -> list[str]:
    """Extract unique HTTP/HTTPS URLs from user input."""

    urls = re.findall(r"https?://[^\s<>\"']+", text, re.IGNORECASE)

    cleaned = []

    for url in urls:
        url = url.rstrip(".,;:!?)\]}")

        if url not in cleaned:
            cleaned.append(url)

    return cleaned


# --------------------------------------------------
# URL VALIDATION
# --------------------------------------------------

def validate_url(url: str) -> bool:
    """
    Validate a public HTTP/HTTPS URL.

    Reject localhost, private IPs, reserved IPs and
    hostnames that resolve to non-public IP addresses.
    """

    try:
        parsed = urlparse(url)

        if parsed.scheme.lower() not in ("http", "https"):
            return False

        if parsed.username or parsed.password:
            return False

        hostname = parsed.hostname

        if not hostname:
            return False

        hostname = hostname.rstrip(".").lower()

        if hostname in ("localhost", "localhost.localdomain"):
            return False

        if hostname.endswith((".local", ".internal", ".localhost")):
            return False

        if parsed.port is not None and not (
            1 <= parsed.port <= 65535
        ):
            return False

        # Check literal IP addresses.
        try:
            address = ipaddress.ip_address(hostname)

            if not address.is_global:
                return False

            return True

        except ValueError:
            pass

        # Resolve hostnames and reject non-public addresses.
        try:
            addresses = socket.getaddrinfo(
                hostname,
                parsed.port or (443 if parsed.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )

            if not addresses:
                return False

            for result in addresses:
                resolved_ip = result[4][0]
                address = ipaddress.ip_address(resolved_ip)

                if not address.is_global:
                    return False

            return True

        except (socket.gaierror, ValueError, OSError):
            return False

    except Exception:
        return False


# --------------------------------------------------
# WEBPAGE DISCOVERY
# --------------------------------------------------

def discover_pages(
    query: str,
    max_results: int = 5,
) -> list[dict]:
    """
    Discover candidate webpages using DuckDuckGo.

    Returns title, URL and search snippet.
    """

    if not query.strip():
        raise ValueError("Search query cannot be empty.")

    if max_results < 1:
        raise ValueError("max_results must be at least 1.")

    try:
        from ddgs import DDGS

        results = []

        with DDGS() as ddgs:
            search_results = ddgs.text(
                query,
                max_results=max_results,
            )

            for item in search_results or []:

                url = item.get("href") or item.get("url")

                if not url or not validate_url(url):
                    continue

                results.append({
                    "title": item.get("title") or urlparse(url).netloc,
                    "url": url,
                    "snippet": item.get("body", ""),
                })

        return results

    except ImportError as exc:
        raise RuntimeError(
            "DuckDuckGo search dependency is missing. "
            "Install it using: python -m pip install ddgs"
        ) from exc

    except Exception as exc:
        raise RuntimeError(
            f"Webpage discovery failed: {exc}"
        ) from exc


# --------------------------------------------------
# WEBPAGE DOWNLOADING
# --------------------------------------------------

def _download_page(
    url: str,
    timeout: int = DEFAULT_TIMEOUT,
) -> tuple[str, str]:
    """
    Download HTML while checking redirect destinations.

    Returns final URL and HTML content.
    """

    import requests

    current_url = url

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (compatible; DocumentQABot/1.0)"
        )
    }

    for redirect_count in range(MAX_REDIRECTS + 1):

        if not validate_url(current_url):
            raise ValueError(
                f"Unsupported or non-public URL: {current_url}"
            )

        response = requests.get(
            current_url,
            timeout=timeout,
            headers=headers,
            allow_redirects=False,
            stream=True,
        )

        try:

            # Handle redirects manually.
            if response.is_redirect or response.is_permanent_redirect:

                location = response.headers.get("Location")

                if not location:
                    raise ValueError(
                        "Redirect response did not contain a destination."
                    )

                if redirect_count >= MAX_REDIRECTS:
                    raise ValueError("Maximum redirect limit exceeded.")

                current_url = urljoin(current_url, location)
                continue

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if (
                "text/html" not in content_type
                and "application/xhtml+xml" not in content_type
            ):
                raise ValueError(
                    "The supplied URL does not return an HTML webpage."
                )

            content_length = response.headers.get("Content-Length")

            if content_length:
                try:
                    if int(content_length) > MAX_DOWNLOAD_SIZE:
                        raise ValueError(
                            "Webpage exceeds the 5 MB download limit."
                        )
                except ValueError as exc:
                    if "download limit" in str(exc):
                        raise

            downloaded = bytearray()

            for chunk in response.iter_content(chunk_size=8192):

                if not chunk:
                    continue

                downloaded.extend(chunk)

                if len(downloaded) > MAX_DOWNLOAD_SIZE:
                    raise ValueError(
                        "Webpage exceeds the 5 MB download limit."
                    )

            html = bytes(downloaded).decode(
                response.encoding or "utf-8",
                errors="replace",
            )

            return current_url, html

        finally:
            response.close()

    raise RuntimeError("Unable to download webpage.")


# --------------------------------------------------
# WEBPAGE EXTRACTION
# --------------------------------------------------

def scrape_page(
    url: str,
    timeout: int = DEFAULT_TIMEOUT,
) -> str:
    """Fetch a public webpage and extract its readable article text."""

    if not validate_url(url):
        raise ValueError("Invalid or unsupported public webpage URL.")

    import trafilatura

    final_url, html = _download_page(url, timeout)

    text = trafilatura.extract(
        html,
        url=final_url,
        include_comments=False,
        include_tables=True,
        favor_recall=True,
    )

    return " ".join((text or "").split())


def _extract_page_title(url: str, html: str) -> str:
    """Extract the webpage title using Trafilatura metadata."""

    try:
        import trafilatura

        metadata = trafilatura.extract_metadata(html)

        if metadata and metadata.title:
            return metadata.title.strip()

    except Exception:
        pass

    return urlparse(url).netloc


# --------------------------------------------------
# DIRECT URL SCRAPING
# --------------------------------------------------

def scrape_direct_urls(
    urls: list[str],
) -> list[dict]:
    """
    Scrape user-provided URLs directly.

    Does not invoke DuckDuckGo discovery.
    """

    pages = []
    errors = []

    for url in urls:

        if not validate_url(url):
            errors.append(f"{url}: Invalid or unsupported URL.")
            continue

        try:

            final_url, html = _download_page(url)

            content = scrape_page(final_url)

            if len(content) < MIN_CONTENT_LENGTH:
                errors.append(
                    f"{url}: Insufficient readable webpage content."
                )
                continue

            title = _extract_page_title(final_url, html)

            pages.append({
                "title": title,
                "url": final_url,
                "content": content,
            })

        except Exception as exc:

            errors.append(f"{url}: {exc}")

    if not pages and errors:
        raise RuntimeError(
            "Could not scrape the supplied webpage(s):\n"
            + "\n".join(errors)
        )

    return pages


# --------------------------------------------------
# SEARCH-BASED SCRAPING
# --------------------------------------------------

def scrape_search_results(
    query: str,
    max_results: int = 5,
    max_pages: int = 5,
) -> list[dict]:
    """
    Discover webpages and scrape readable content.

    Used when the user provides a search query
    instead of a direct webpage URL.
    """

    candidates = discover_pages(
        query,
        max_results=max_results,
    )

    pages = []
    errors = []

    for item in candidates[:max_pages]:

        try:

            final_url, html = _download_page(item["url"])

            content = scrape_page(final_url)

            if len(content) < MIN_CONTENT_LENGTH:
                continue

            title = _extract_page_title(final_url, html)

            pages.append({
                "title": title or item["title"],
                "url": final_url,
                "content": content,
            })

        except Exception as exc:
            errors.append(f"{item['url']}: {exc}")

    if not pages:
        if not candidates:
            raise RuntimeError(
                "No search results were found. "
                "Try another search query or provide a direct URL."
            )

        raise RuntimeError(
            "Search results were found, but no readable webpages "
            "could be extracted. " + "; ".join(errors[:3])
        )

    return pages


# --------------------------------------------------
# WEBPAGE CHUNKING
# --------------------------------------------------

def chunk_web_pages(
    pages: list[dict],
    chunk_size: int = 900,
    overlap: int = 150,
) -> list[dict]:
    """Split scraped webpages into overlapping text chunks."""

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "Use chunk_size > 0 and 0 <= overlap < chunk_size."
        )

    chunks = []

    for page in pages:

        text = page.get("content", "").strip()

        if not text:
            continue

        start = 0

        while start < len(text):

            end = min(start + chunk_size, len(text))
            piece = text[start:end].strip()

            if piece:

                chunks.append({
                    "source_type": "web",
                    "source_title": page.get("title", "Webpage"),
                    "source_url": page["url"],
                    "text": piece,
                })

            if end == len(text):
                break

            start = end - overlap

    return chunks


# --------------------------------------------------
# WEB SEMANTIC RETRIEVAL
# --------------------------------------------------

def retrieve_web_chunks(
    chunks: list[dict],
    vectors: list[list[float]],
    query_vector: list[float],
    top_k: int = 5,
) -> list[dict]:
    """Retrieve relevant webpage chunks using cosine similarity."""

    if not chunks or not vectors or top_k <= 0:
        return []

    matrix = np.asarray(vectors, dtype=np.float32)
    query = np.asarray(query_vector, dtype=np.float32)

    if (
        matrix.ndim != 2
        or len(matrix) != len(chunks)
        or query.ndim != 1
        or matrix.shape[1] != query.shape[0]
    ):
        raise ValueError(
            "Web embeddings and chunks have incompatible dimensions."
        )

    matrix_norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True,
    )

    query_norm = np.linalg.norm(query)

    if query_norm == 0:
        return []

    scores = (
        matrix / np.maximum(matrix_norms, 1e-12)
    ) @ (query / query_norm)

    order = np.argsort(scores)[::-1][:top_k]

    return [
        {
            **chunks[int(i)],
            "similarity": float(scores[int(i)]),
        }
        for i in order
    ]
