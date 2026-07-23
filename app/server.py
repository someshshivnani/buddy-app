import base64
import hashlib
import html
import json
import math
import os
import re
import secrets
import ssl
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, urlparse, urlencode, parse_qs
from urllib.request import Request
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent
STATIC_DIR = ROOT_DIR / "static"
DATA_DIR = ROOT_DIR / "data"
CONFIG_FILE = ROOT_DIR / "confluence_config.json"
ENV_FILE = ROOT_DIR.parent / ".env"

EMBEDDING_DIM = 128
CHUNK_SIZE = 900
CHUNK_OVERLAP = 180
DEFAULT_RETRIEVAL_LIMIT = 5
WEAVIATE_CLASS = "BuddyChunk"


def load_json(name: str):
    path = DATA_DIR / name
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


CONFLUENCE_DOCS = load_json("confluence_demo.json")
MOM_DATA = load_json("mom_demo.json")
MAIL2ARTIFACT_DEMO_THREADS = load_json("mail2artifact_demo_threads.json")
HR_DATA = load_json("hr_demo.json")
JOINER_DATA = load_json("joiner_demo.json")

GMAIL_TOKEN_FILE = ROOT_DIR / "gmail_tokens.json"


def load_local_env():
    if not ENV_FILE.exists():
        return
    with ENV_FILE.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and value and key not in os.environ:
                os.environ[key] = value


def read_env_map():
    env_map = {}
    if not ENV_FILE.exists():
        return env_map
    with ENV_FILE.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or "=" not in stripped:
                continue
            key, value = stripped.split("=", 1)
            env_map[key.strip()] = value.strip()
    return env_map


def save_env_map(env_map: dict):
    lines = [f"{key}={value}" for key, value in sorted(env_map.items())]
    with ENV_FILE.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(lines) + ("\n" if lines else ""))


def persist_secret(key: str, value: str):
    env_map = read_env_map()
    env_map[key] = value
    save_env_map(env_map)
    os.environ[key] = value


def get_runtime_env(key: str, default: str = ""):
    load_local_env()
    return os.getenv(key, default)


def normalize_domain(domain: str):
    return (domain or "").strip().replace(".atlassian.net", "")


def normalize_space_key(space_key: str):
    return (space_key or "").strip().lstrip("~")


def build_space_id(domain: str, space_key: str):
    clean_domain = normalize_domain(domain).lower()
    clean_space_key = normalize_space_key(space_key)
    return f"{clean_domain}:{clean_space_key}"


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat()


def ensure_absolute_confluence_url(domain: str, url: str):
    if not url:
        return "#"
    if url.startswith("http://") or url.startswith("https://"):
        return url
    clean_domain = normalize_domain(domain)
    base = f"https://{clean_domain}.atlassian.net"
    if url.startswith("/wiki/"):
        return f"{base}{url}"
    if url.startswith("/"):
        return f"{base}/wiki{url}"
    return f"{base}/wiki/{url}"


def canonicalize_confluence_url(url: str):
    if not url or url == "#":
        return url
    if not (url.startswith("http://") or url.startswith("https://")):
        return url
    parsed = urlparse(url)
    if parsed.netloc.endswith(".atlassian.net") and not parsed.path.startswith("/wiki/"):
        return parsed._replace(path=f"/wiki{parsed.path}").geturl()
    return url


def compact_whitespace(text: str):
    return re.sub(r"\s+", " ", (text or "")).strip()


def html_to_text(raw_html: str):
    if not raw_html:
        return ""
    text = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", raw_html)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</p\s*>", "\n", text)
    text = re.sub(r"(?i)</h[1-6]\s*>", "\n", text)
    text = re.sub(r"(?i)</li\s*>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize(text: str):
    return re.findall(r"[a-z0-9][a-z0-9_\-]{1,}", (text or "").lower())


def build_embedding(text: str, dimensions: int = EMBEDDING_DIM):
    vector = [0.0] * dimensions
    tokens = tokenize(text)
    if not tokens:
        return vector
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        index = int.from_bytes(digest[:4], "big") % dimensions
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        weight = 1.0 + min(len(token), 12) / 12.0
        vector[index] += sign * weight
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0:
        return vector
    return [value / norm for value in vector]


def stable_uuid(text: str):
    digest = hashlib.md5((text or "").encode("utf-8")).hexdigest()
    return f"{digest[:8]}-{digest[8:12]}-{digest[12:16]}-{digest[16:20]}-{digest[20:32]}"


def cosine_similarity(left: list[float], right: list[float]):
    if not left or not right:
        return 0.0
    return max(0.0, sum(a * b for a, b in zip(left, right)))


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP):
    cleaned = text.strip()
    if not cleaned:
        return []

    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", cleaned) if part.strip()]
    chunks = []
    current = ""

    for paragraph in paragraphs or [cleaned]:
        if len(paragraph) <= chunk_size:
            candidate = f"{current}\n\n{paragraph}".strip() if current else paragraph
            if len(candidate) <= chunk_size:
                current = candidate
                continue
            if current:
                chunks.append(current)
            current = paragraph
            continue

        sentences = re.split(r"(?<=[.!?])\s+", paragraph)
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
            candidate = f"{current} {sentence}".strip() if current else sentence
            if len(candidate) <= chunk_size:
                current = candidate
                continue
            if current:
                chunks.append(current)
                current = current[-overlap:].strip()
            if len(sentence) > chunk_size:
                for start in range(0, len(sentence), max(1, chunk_size - overlap)):
                    piece = sentence[start:start + chunk_size].strip()
                    if piece:
                        chunks.append(piece)
                current = ""
            else:
                current = sentence

    if current:
        chunks.append(current)

    return [compact_whitespace(chunk) for chunk in chunks if compact_whitespace(chunk)]


def build_chunks_for_page(space_id: str, space_name: str, page: dict):
    body = page.get("body", "").strip()
    title = page.get("title", "Untitled").strip()
    source_text = body or title
    chunks = split_into_chunks(source_text)
    if not chunks:
        return []

    result = []
    for index, chunk_text in enumerate(chunks):
        result.append({
            "id": f"{space_id}:{page.get('id', 'page')}:{index}",
            "spaceId": space_id,
            "spaceName": space_name,
            "pageId": page.get("id"),
            "title": title,
            "url": page.get("url", "#"),
            "text": chunk_text,
            "chunkIndex": index,
        })
    return result


def build_chunks_for_space(space: dict):
    space_id = space.get("id") or build_space_id(space.get("domain"), space.get("spaceKey"))
    space_name = f"{space.get('domain')} / {space.get('spaceKey')}"
    chunks = []
    for page in space.get("pages", []):
        page_copy = dict(page)
        page_copy["url"] = ensure_absolute_confluence_url(space.get("domain"), page.get("url", "#"))
        chunks.extend(build_chunks_for_page(space_id, space_name, page_copy))
    return chunks


def vector_store_settings():
    provider = get_runtime_env("VECTOR_DB_PROVIDER", "").strip().lower()
    endpoint = get_runtime_env("VECTOR_DB_ENDPOINT", "").strip().rstrip("/")
    api_key = get_runtime_env("VECTOR_DB_API_KEY", "").strip()
    collection = get_runtime_env("VECTOR_DB_COLLECTION", "buddy_confluence_chunks").strip()
    enabled = provider in ("qdrant", "weaviate") and bool(endpoint)
    return {
        "provider": provider or "local",
        "endpoint": endpoint,
        "apiKey": api_key,
        "collection": collection,
        "enabled": enabled,
        "supported": provider in ("", "qdrant", "weaviate"),
    }


def vector_store_summary():
    settings = vector_store_settings()
    if settings["enabled"]:
        status = "configured"
        provider_name = "Qdrant" if settings["provider"] == "qdrant" else "Weaviate"
        message = f"{provider_name} collection '{settings['collection']}' is configured"
    elif settings["provider"] in ("qdrant", "weaviate"):
        status = "missing_config"
        provider_name = "Qdrant" if settings["provider"] == "qdrant" else "Weaviate"
        message = f"{provider_name} provider selected, but VECTOR_DB_ENDPOINT is missing"
    elif settings["provider"] == "local":
        status = "local_only"
        message = "Using local hybrid retrieval only"
    else:
        status = "unsupported"
        message = f"Vector provider '{settings['provider']}' is not wired yet"
    return {
        "provider": settings["provider"],
        "enabled": settings["enabled"],
        "collection": settings["collection"],
        "status": status,
        "message": message,
    }


def request_json(url: str, *, method: str = "GET", headers: dict | None = None, payload=None, timeout: int = 20, context=None):
    request = Request(url, method=method)
    for key, value in (headers or {}).items():
        request.add_header(key, value)
    if payload is not None:
        request.data = json.dumps(payload).encode("utf-8")
        request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
        raw = response.read().decode("utf-8")
        if not raw.strip():
            return {}
        return json.loads(raw)


def qdrant_headers():
    settings = vector_store_settings()
    headers = {}
    if settings["apiKey"]:
        headers["api-key"] = settings["apiKey"]
    return headers


def weaviate_headers():
    settings = vector_store_settings()
    headers = {}
    if settings["apiKey"]:
        headers["Authorization"] = f"Bearer {settings['apiKey']}"
    return headers


def ensure_qdrant_collection():
    settings = vector_store_settings()
    if not settings["enabled"]:
        return {"ok": False, "message": "Qdrant is not configured"}

    url = f"{settings['endpoint']}/collections/{quote(settings['collection'])}"
    payload = {"vectors": {"size": EMBEDDING_DIM, "distance": "Cosine"}}
    try:
        request_json(url, method="PUT", headers=qdrant_headers(), payload=payload, timeout=20)
        return {"ok": True}
    except urllib.error.HTTPError as error:
        if error.code in (200, 201, 202, 409):
            return {"ok": True}
        body = error.read().decode("utf-8", errors="ignore")
        return {"ok": False, "message": f"Qdrant collection error (HTTP {error.code}): {body[:200]}"}
    except Exception as error:
        return {"ok": False, "message": f"Qdrant connection error: {error}"}


def delete_qdrant_points_by_chunk_ids(chunk_ids: list[str]):
    settings = vector_store_settings()
    if not settings["enabled"]:
        return {"ok": False, "message": "Qdrant is not configured"}

    point_ids = [stable_uuid(chunk_id) for chunk_id in chunk_ids if chunk_id]
    if not point_ids:
        return {"ok": True}

    url = f"{settings['endpoint']}/collections/{quote(settings['collection'])}/points/delete?wait=true"
    payload = {"points": point_ids}
    try:
        request_json(url, method="POST", headers=qdrant_headers(), payload=payload, timeout=60)
        return {"ok": True}
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="ignore")
        if error.code == 404:
            return {"ok": True}
        return {"ok": False, "message": f"Qdrant delete failed (HTTP {error.code}): {body[:200]}"}
    except Exception as error:
        return {"ok": False, "message": f"Qdrant delete failed: {error}"}


def sync_chunks_to_qdrant(chunks: list[dict], old_chunk_ids: list[str] | None = None):
    settings = vector_store_settings()
    if not settings["enabled"]:
        return {"status": "disabled", "indexedCount": 0, "message": "Qdrant is not configured"}

    collection_status = ensure_qdrant_collection()
    if not collection_status.get("ok"):
        return {"status": "error", "indexedCount": 0, "message": collection_status.get("message", "Collection setup failed")}

    delete_status = delete_qdrant_points_by_chunk_ids(old_chunk_ids or [])
    if not delete_status.get("ok"):
        return {"status": "error", "indexedCount": 0, "message": delete_status.get("message", "Qdrant cleanup failed")}

    if not chunks:
        return {"status": "skipped", "indexedCount": 0, "message": "Old chunks cleared. No new chunks to index"}

    points = []
    for chunk in chunks:
        points.append({
            "id": stable_uuid(chunk.get("id", "")),
            "vector": build_embedding(chunk.get("text", "")),
            "payload": {
                "externalId": chunk.get("id"),
                "spaceId": chunk.get("spaceId"),
                "spaceName": chunk.get("spaceName"),
                "pageId": chunk.get("pageId"),
                "title": chunk.get("title"),
                "url": chunk.get("url"),
                "text": chunk.get("text"),
                "chunkIndex": chunk.get("chunkIndex", 0),
            },
        })

    url = f"{settings['endpoint']}/collections/{quote(settings['collection'])}/points?wait=true"
    try:
        request_json(url, method="PUT", headers=qdrant_headers(), payload={"points": points}, timeout=60)
        return {"status": "synced", "indexedCount": len(points), "message": "Chunks indexed in Qdrant"}
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="ignore")
        return {"status": "error", "indexedCount": 0, "message": f"Qdrant upsert failed (HTTP {error.code}): {body[:200]}"}
    except Exception as error:
        return {"status": "error", "indexedCount": 0, "message": f"Qdrant upsert failed: {error}"}


def search_qdrant(question: str, limit: int = DEFAULT_RETRIEVAL_LIMIT):
    settings = vector_store_settings()
    if not settings["enabled"]:
        return []

    url = f"{settings['endpoint']}/collections/{quote(settings['collection'])}/points/search"
    payload = {
        "vector": build_embedding(question),
        "limit": limit,
        "with_payload": True,
    }
    try:
        data = request_json(url, method="POST", headers=qdrant_headers(), payload=payload, timeout=20)
        results = []
        for item in data.get("result", []):
            payload_data = item.get("payload", {}) or {}
            results.append({
                "id": item.get("id"),
                "score": item.get("score", 0.0),
                "externalId": payload_data.get("externalId"),
                "spaceId": payload_data.get("spaceId"),
                "spaceName": payload_data.get("spaceName"),
                "pageId": payload_data.get("pageId"),
                "title": payload_data.get("title"),
                "url": canonicalize_confluence_url(payload_data.get("url")),
                "text": payload_data.get("text", ""),
                "chunkIndex": payload_data.get("chunkIndex", 0),
                "retrievalMethod": "qdrant",
            })
        return results
    except Exception as error:
        print(f"[DEBUG] Qdrant search failed: {error}")
        return []


def ensure_weaviate_collection():
    settings = vector_store_settings()
    if settings["provider"] != "weaviate" or not settings["enabled"]:
        return {"ok": False, "message": "Weaviate is not configured"}

    url = f"{settings['endpoint']}/v1/schema"
    schema_payload = {
        "class": WEAVIATE_CLASS,
        "vectorizer": "none",
        "properties": [
            {"name": "spaceId", "dataType": ["text"]},
            {"name": "spaceName", "dataType": ["text"]},
            {"name": "pageId", "dataType": ["text"]},
            {"name": "title", "dataType": ["text"]},
            {"name": "url", "dataType": ["text"]},
            {"name": "text", "dataType": ["text"]},
            {"name": "chunkIndex", "dataType": ["int"]},
            {"name": "externalId", "dataType": ["text"]},
        ],
    }
    try:
        request_json(url, method="POST", headers=weaviate_headers(), payload=schema_payload, timeout=30)
        return {"ok": True}
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="ignore")
        if error.code == 422 and "already exists" in body.lower():
            return {"ok": True}
        return {"ok": False, "message": f"Weaviate schema error (HTTP {error.code}): {body[:200]}"}
    except Exception as error:
        return {"ok": False, "message": f"Weaviate connection error: {error}"}


def sync_chunks_to_weaviate(chunks: list[dict]):
    if not chunks:
        return {"status": "skipped", "indexedCount": 0, "message": "No chunks to index"}

    settings = vector_store_settings()
    if settings["provider"] != "weaviate" or not settings["enabled"]:
        return {"status": "disabled", "indexedCount": 0, "message": "Weaviate is not configured"}

    collection_status = ensure_weaviate_collection()
    if not collection_status.get("ok"):
        return {"status": "error", "indexedCount": 0, "message": collection_status.get("message", "Collection setup failed")}

    objects = []
    for chunk in chunks:
        object_id = hashlib.md5(chunk.get("id", "").encode("utf-8")).hexdigest()
        formatted_uuid = f"{object_id[:8]}-{object_id[8:12]}-{object_id[12:16]}-{object_id[16:20]}-{object_id[20:32]}"
        objects.append({
            "class": WEAVIATE_CLASS,
            "id": formatted_uuid,
            "vector": build_embedding(chunk.get("text", "")),
            "properties": {
                "spaceId": chunk.get("spaceId"),
                "spaceName": chunk.get("spaceName"),
                "pageId": chunk.get("pageId"),
                "title": chunk.get("title"),
                "url": chunk.get("url"),
                "text": chunk.get("text"),
                "chunkIndex": chunk.get("chunkIndex", 0),
                "externalId": chunk.get("id"),
            },
        })

    url = f"{settings['endpoint']}/v1/batch/objects"
    try:
        request_json(url, method="POST", headers=weaviate_headers(), payload={"objects": objects}, timeout=60)
        return {"status": "synced", "indexedCount": len(objects), "message": "Chunks indexed in Weaviate"}
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="ignore")
        return {"status": "error", "indexedCount": 0, "message": f"Weaviate batch insert failed (HTTP {error.code}): {body[:200]}"}
    except Exception as error:
        return {"status": "error", "indexedCount": 0, "message": f"Weaviate batch insert failed: {error}"}


def search_weaviate(question: str, limit: int = DEFAULT_RETRIEVAL_LIMIT):
    settings = vector_store_settings()
    if settings["provider"] != "weaviate" or not settings["enabled"]:
        return []

    query_vector = ", ".join(str(value) for value in build_embedding(question))
    graphql_query = {
        "query": (
            "{Get{"
            f"{WEAVIATE_CLASS}("
            f'nearVector:{{vector:[{query_vector}]}} '
            f"limit:{limit}"
            "){title url text spaceName pageId spaceId chunkIndex _additional{certainty distance}}}}"
        )
    }

    try:
        data = request_json(f"{settings['endpoint']}/v1/graphql", method="POST", headers=weaviate_headers(), payload=graphql_query, timeout=30)
        items = data.get("data", {}).get("Get", {}).get(WEAVIATE_CLASS, [])
        results = []
        for item in items:
            additional = item.get("_additional", {}) or {}
            certainty = additional.get("certainty")
            distance = additional.get("distance")
            score = certainty if certainty is not None else max(0.0, 1.0 - float(distance or 1.0))
            results.append({
                "title": item.get("title"),
                "url": item.get("url"),
                "text": item.get("text", ""),
                "spaceName": item.get("spaceName"),
                "pageId": item.get("pageId"),
                "spaceId": item.get("spaceId"),
                "chunkIndex": item.get("chunkIndex", 0),
                "score": score,
                "retrievalMethod": "weaviate",
            })
        return results
    except Exception as error:
        print(f"[DEBUG] Weaviate search failed: {error}")
        return []


def build_keyword_score(question: str, text: str, title: str = ""):
    question_tokens = set(tokenize(question))
    if not question_tokens:
        return 0.0

    text_tokens = set(tokenize(f"{title} {text}"))
    if not text_tokens:
        return 0.0

    overlap = len(question_tokens & text_tokens)
    direct_phrase_bonus = 0.2 if question.lower() in f"{title} {text}".lower() else 0.0
    title_bonus = 0.15 if any(token in title.lower() for token in question_tokens) else 0.0
    return min(1.0, (overlap / max(1, len(question_tokens))) + direct_phrase_bonus + title_bonus)


def extract_exact_section_answer(question: str, chunks: list[dict]):
    question_tokens = tokenize(question)
    if len(question_tokens) < 2:
        return None

    skip_tokens = {"db", "buddy", "what", "is", "the", "of", "for", "about", "please", "give", "tell", "me"}
    filtered_tokens = [token for token in question_tokens if token not in skip_tokens]
    preferred_phrases = []
    for size in range(min(4, len(filtered_tokens)), 1, -1):
        for start in range(0, len(filtered_tokens) - size + 1):
            phrase = " ".join(filtered_tokens[start:start + size]).strip()
            if len(phrase) >= 6:
                preferred_phrases.append(phrase)

    best_match = None
    best_score = -1
    for chunk in chunks[:5]:
        text = html.unescape(chunk.get("text", "") or "")
        if not text.strip():
            continue

        for phrase in preferred_phrases:
            pattern = re.compile(
                rf"((?:\d+\.\s+)?{re.escape(phrase)}[\s\S]*?)(?=\s+\d+\.\s+[A-Z]|\Z)",
                re.IGNORECASE,
            )
            match = pattern.search(text)
            if not match:
                continue
            candidate = compact_whitespace(match.group(1))
            if not candidate:
                continue
            phrase_size = len(phrase.split())
            heading_bonus = 30 if re.search(rf"(?:^|\s)(?:\d+\.\s+)?{re.escape(phrase)}", candidate, re.IGNORECASE) else 0
            score = (phrase_size * 20) + heading_bonus + int(chunk.get("score", 0.0) * 100)
            if score > best_score:
                best_score = score
                best_match = candidate

    if not best_match:
        return None

    if ":" in best_match:
        prefix, suffix = best_match.split(":", 1)
        bullet_items = [item.strip().rstrip(".") for item in re.split(r"\.\s+", suffix) if item.strip()]
        if 2 <= len(bullet_items) <= 8:
            return prefix.strip() + ":\n- " + "\n- ".join(bullet_items)
    return best_match


def search_local_chunks(question: str, spaces: list[dict], limit: int = DEFAULT_RETRIEVAL_LIMIT):
    question_vector = build_embedding(question)
    candidates = []
    for space in spaces:
        for chunk in space.get("chunks", []):
            text = chunk.get("text", "")
            title = chunk.get("title", "")
            keyword_score = build_keyword_score(question, text, title)
            semantic_score = cosine_similarity(question_vector, build_embedding(f"{title}\n{text}"))
            combined_score = (semantic_score * 0.6) + (keyword_score * 0.4)
            if combined_score >= 0.12:
                enriched = dict(chunk)
                enriched["score"] = combined_score
                enriched["retrievalMethod"] = "local"
                candidates.append(enriched)

    candidates.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    return candidates[:limit]


def normalize_page(space_domain: str, page: dict):
    body = compact_whitespace(page.get("body", ""))
    url = ensure_absolute_confluence_url(space_domain, page.get("url", "#"))
    return {
        "id": str(page.get("id", "")),
        "title": page.get("title", "Untitled"),
        "url": url,
        "body": body,
        "updatedAt": page.get("updatedAt", ""),
    }


def normalize_space(space: dict):
    clean_domain = normalize_domain(space.get("domain"))
    clean_space_key = normalize_space_key(space.get("spaceKey"))
    email = (space.get("email") or "").strip()
    if not clean_domain or not clean_space_key or not email:
        return None

    pages = [normalize_page(clean_domain, page) for page in space.get("pages", [])]
    clean_space = {
        "id": space.get("id") or build_space_id(clean_domain, clean_space_key),
        "domain": clean_domain,
        "spaceKey": clean_space_key,
        "email": email,
        "pages": pages,
        "lastSyncedAt": space.get("lastSyncedAt", ""),
    }
    chunks = space.get("chunks") or build_chunks_for_space(clean_space)
    clean_space["chunks"] = [
        {
            "id": chunk.get("id"),
            "spaceId": chunk.get("spaceId") or clean_space["id"],
            "spaceName": chunk.get("spaceName") or f"{clean_domain} / {clean_space_key}",
            "pageId": chunk.get("pageId"),
            "title": chunk.get("title", "Untitled"),
            "url": ensure_absolute_confluence_url(clean_domain, chunk.get("url", "#")),
            "text": compact_whitespace(chunk.get("text", "")),
            "chunkIndex": chunk.get("chunkIndex", 0),
        }
        for chunk in chunks
        if compact_whitespace(chunk.get("text", ""))
    ]
    clean_space["pageCount"] = len(clean_space["pages"])
    clean_space["chunkCount"] = len(clean_space["chunks"])
    clean_space["vectorSync"] = space.get("vectorSync", {})
    return clean_space


def normalize_config(raw_config):
    if not raw_config:
        return {"spaces": []}

    if "spaces" in raw_config:
        config = {
            "spaces": raw_config.get("spaces", []),
        }
    else:
        legacy_space = None
        if raw_config.get("domain") and raw_config.get("spaceKey") and raw_config.get("email"):
            legacy_space = {
                "id": build_space_id(raw_config.get("domain"), raw_config.get("spaceKey")),
                "domain": raw_config.get("domain"),
                "spaceKey": raw_config.get("spaceKey"),
                "email": raw_config.get("email"),
                "pages": raw_config.get("pages", []),
                "lastSyncedAt": raw_config.get("lastSyncedAt", ""),
            }
        config = {
            "spaces": [legacy_space] if legacy_space else [],
        }

    normalized_spaces = []
    for raw_space in config.get("spaces", []):
        normalized = normalize_space(raw_space or {})
        if normalized:
            normalized_spaces.append(normalized)

    return {"spaces": normalized_spaces}


def load_config():
    if CONFIG_FILE.exists():
        with open(CONFIG_FILE, "r", encoding="utf-8") as handle:
            return normalize_config(json.load(handle))
    return {"spaces": []}


def save_config(config):
    normalized = normalize_config(config)
    with open(CONFIG_FILE, "w", encoding="utf-8") as handle:
        json.dump(normalized, handle)


def list_space_summaries(config):
    summaries = []
    for space in config.get("spaces", []):
        summaries.append({
            "id": space.get("id"),
            "domain": space.get("domain"),
            "spaceKey": space.get("spaceKey"),
            "email": space.get("email"),
            "pageCount": space.get("pageCount", len(space.get("pages", []))),
            "chunkCount": space.get("chunkCount", len(space.get("chunks", []))),
            "lastSyncedAt": space.get("lastSyncedAt", ""),
            "vectorSync": space.get("vectorSync", {}),
        })
    return summaries


def build_confluence_headers(auth_string: str):
    return {
        "Authorization": f"Basic {auth_string}",
        "Accept": "application/json",
        "User-Agent": "BuddyApp/1.0",
    }


def fetch_page_detail(full_domain: str, page_id: str, headers: dict, ssl_context):
    url = f"https://{full_domain}/wiki/rest/api/content/{quote(str(page_id))}?expand=body.storage,version"
    return request_json(url, headers=headers, timeout=30, context=ssl_context)


def fetch_page_batch(full_domain: str, candidate_space_key: str, headers: dict, ssl_context):
    pages = []
    start = 0
    limit = 50
    while True:
        url = f"https://{full_domain}/wiki/rest/api/space/{quote(candidate_space_key)}/content/page?limit={limit}&start={start}"
        data = request_json(url, headers=headers, timeout=30, context=ssl_context)
        batch = data.get("results", [])
        for page in batch:
            detail = fetch_page_detail(full_domain, page.get("id"), headers, ssl_context)
            storage_html = detail.get("body", {}).get("storage", {}).get("value", "")
            body_text = html_to_text(storage_html)
            page_url = detail.get("_links", {}).get("webui") or page.get("_links", {}).get("webui", "#")
            pages.append({
                "id": str(page.get("id")),
                "title": page.get("title", "Untitled"),
                "url": ensure_absolute_confluence_url(full_domain, page_url),
                "body": body_text,
                "updatedAt": detail.get("version", {}).get("when", ""),
            })
        next_link = data.get("_links", {}).get("next")
        if not next_link or not batch:
            break
        start += limit
    return pages


def fetch_confluence_pages(domain, space_key, email, token):
    """Fetch pages from Confluence and pull full page body content."""
    if not domain or not space_key or not email or not token:
        return {"error": "Missing required fields: domain, space_key, email, or token", "pages": []}

    domain = normalize_domain(domain)
    clean_space_key = normalize_space_key(space_key)
    original_space_key = (space_key or "").strip()
    email = email.strip()
    full_domain = f"{domain}.atlassian.net"

    try:
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE

        auth_string = base64.b64encode(f"{email}:{token}".encode()).decode()
        headers = build_confluence_headers(auth_string)

        for candidate in [clean_space_key, f"~{clean_space_key}"]:
            try:
                pages = fetch_page_batch(full_domain, candidate, headers, ssl_context)
                print(f"[DEBUG] Successfully fetched {len(pages)} pages for {candidate}")
                return {"error": None, "pages": pages}
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    continue
                if error.code == 401:
                    return {
                        "error": "❌ Invalid email or API token.\n\nVerify:\n1. Email matches your Atlassian account\n2. API token is valid from https://id.atlassian.com/manage-profile/security/api-tokens\n3. API tokens expire after 1 year - generate a new one if needed",
                        "pages": [],
                    }
                if error.code == 403:
                    return {"error": "❌ Access Denied. You may not have permission to access this space.", "pages": []}
                error_body = error.read().decode("utf-8", errors="ignore")
                return {"error": f"❌ Confluence API Error (HTTP {error.code}): {error_body[:200]}", "pages": []}

        return {"error": f'❌ Space not found. "{original_space_key}" does not exist. Check your Confluence URL.', "pages": []}
    except urllib.error.URLError:
        return {
            "error": f"❌ Cannot connect to {full_domain}. Verify:\n1. Domain is correct\n2. You have internet connection\n3. Confluence is accessible",
            "pages": [],
        }
    except json.JSONDecodeError:
        return {"error": "❌ Invalid response from Confluence API", "pages": []}
    except Exception as error:
        print(f"[DEBUG] Error: {type(error).__name__}: {error}")
        return {"error": f"❌ Error: {error}", "pages": []}


def find_best_match(question: str, docs: list[dict], limit: int = 3):
    lowered = question.lower()
    results = []
    for doc in docs:
        score = 0
        for keyword in doc.get("keywords", []):
            if keyword.lower() in lowered:
                score += 2
        if score == 0 and (doc.get("title", "").lower() in lowered or doc.get("summary", "").lower() in lowered):
            score += 1
        if score > 0:
            results.append((score, doc))
    results.sort(reverse=True)
    return [doc for _, doc in results[:limit]]


def query_openrouter(question: str, context_chunks: list[dict], openrouter_api_key: str):
    if not openrouter_api_key:
        return {"answer": None, "error": "missing_openrouter_api_key", "model": None}

    try:
        def extract_relevant_passage(question_text: str, chunks: list[dict]):
            question_tokens = set(tokenize(question_text))
            best_text = ""
            best_score = -1
            for chunk in chunks[:5]:
                text = html.unescape(chunk.get("text", "") or "")
                candidates = [part.strip() for part in re.split(r"(?<=[.!?])\s+|\n+", text) if part.strip()]
                if not candidates and text.strip():
                    candidates = [text.strip()]
                for candidate in candidates:
                    candidate_tokens = set(tokenize(candidate))
                    overlap = len(question_tokens & candidate_tokens)
                    phrase_bonus = 3 if question_text.lower() in candidate.lower() else 0
                    score = overlap + phrase_bonus
                    if score > best_score and candidate:
                        best_score = score
                        best_text = compact_whitespace(candidate)
            return best_text

        def sanitize_chunk_text(text: str):
            cleaned = html.unescape(text or "")
            cleaned = re.sub(r"\s+", " ", cleaned)
            cleaned = cleaned.encode("ascii", "ignore").decode("ascii")
            return cleaned.strip()

        def compact_sentences(chunks: list[dict]):
            lines = []
            for chunk in chunks[:3]:
                cleaned_text = sanitize_chunk_text(chunk.get("text", ""))
                parts = re.split(r"(?<=[.!?])\s+", cleaned_text)
                excerpt = " ".join(parts[:2])[:320]
                lines.append(f"{chunk.get('title', 'Untitled')}: {excerpt}")
            return "\n".join(lines)

        context = compact_sentences(context_chunks)
        direct_passage = extract_relevant_passage(question, context_chunks)

        system_prompt = (
            "You are a strict enterprise knowledge extraction assistant. "
            "Use only the provided excerpts. "
            "Do not add architecture details, features, technologies, or conclusions that are not explicitly present in the excerpts. "
            "Prefer exact wording from the excerpts whenever possible. "
            "If the excerpts do not contain the answer, say that clearly."
        )
        user_message = (
            "Knowledge excerpts:\n"
            f"{context}\n\n"
            f"Most relevant exact passage:\n{direct_passage or 'None found'}\n\n"
            f"Question: {question}\n\n"
            "Return the answer with minimal rewriting.\n"
            "Rules:\n"
            "1. If the exact answer is present, quote or closely preserve the original wording.\n"
            "2. Do not introduce new product details, technologies, or assumptions.\n"
            "3. Keep the answer concise.\n"
            "4. If useful, use bullet points copied or lightly cleaned from the excerpts.\n"
            "5. Mention source titles only if explicitly needed.\n"
        )

        candidate_models = [
            "openai/gpt-oss-20b:free",
            "moonshotai/kimi-k2:free",
            "openrouter/auto",
        ]

        print("========== OPENROUTER REQUEST START ==========")
        print("Question:", question)
        print("Context preview:", context[:800])
        print("Candidate models:", ", ".join(candidate_models))

        last_error = None
        for model_name in candidate_models:
            request_data = {
                "model": model_name,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                "temperature": 0.2,
                "max_tokens": 400,
            }

            print("========== BEFORE OPENROUTER ==========")
            print("Model:", model_name)
            print("Payload:", json.dumps(request_data, ensure_ascii=False)[:4000])

            request = Request("https://openrouter.ai/api/v1/chat/completions")
            request.add_header("Authorization", f"Bearer {openrouter_api_key}")
            request.add_header("Content-Type", "application/json")
            request.add_header("HTTP-Referer", "http://127.0.0.1:8000")
            request.add_header("X-Title", "Buddy App")
            request.data = json.dumps(request_data).encode("utf-8")

            try:
                with urllib.request.urlopen(request, timeout=20) as response:
                    raw_body = response.read().decode("utf-8")
                    print("========== AFTER OPENROUTER ==========")
                    print("Model:", model_name)
                    print("Status:", response.status)
                    print("Body:", raw_body[:4000])
                    result = json.loads(raw_body)
                    answer = result["choices"][0]["message"]["content"]
                    print("Returning response to frontend")
                    return {"answer": answer, "error": None, "model": model_name}
            except urllib.error.HTTPError as error:
                error_body = error.read().decode("utf-8", errors="ignore")
                print("========== OPENROUTER ERROR ==========")
                print("Model:", model_name)
                print("Status:", error.code)
                print("Body:", error_body[:4000])
                last_error = f"Model {model_name} failed: HTTP {error.code} {error_body[:1000]}"
            except Exception as error:
                print("========== OPENROUTER ERROR ==========")
                print("Model:", model_name)
                print("Error:", str(error))
                last_error = f"Model {model_name} failed: {error}"

        return {"answer": None, "error": last_error or "unknown_openrouter_error", "model": None}
    except Exception as error:
        print(f"[DEBUG] OpenRouter API Error: {error}")
        error_text = str(error)
        if "model_decommissioned" in error_text or "decommissioned" in error_text.lower():
            error_text = "OpenRouter model is decommissioned. The configured model must be updated to a currently supported model."
        return {"answer": None, "error": error_text, "model": None}


def mail2artifact_demo_search(query: str):
    lowered = (query or "").lower().strip()
    if not lowered:
        return MAIL2ARTIFACT_DEMO_THREADS
    results = []
    for thread in MAIL2ARTIFACT_DEMO_THREADS:
        hay = " ".join([
            thread.get("subject", ""),
            thread.get("snippet", ""),
        ]).lower()
        if lowered in hay:
            results.append(thread)
    if results:
        return results
    tokens = [part.strip() for part in re.split(r"[:\s]+", lowered) if part.strip()]
    for thread in MAIL2ARTIFACT_DEMO_THREADS:
        hay = " ".join([
            thread.get("subject", ""),
            thread.get("snippet", ""),
        ]).lower()
        if any(token in hay for token in tokens):
            results.append(thread)
    return results or MAIL2ARTIFACT_DEMO_THREADS


def get_session_secret():
    secret_value = get_runtime_env("BUDDY_SESSION_SECRET", "").strip()
    if secret_value:
        return secret_value
    fallback = get_runtime_env("OPENROUTER_API_KEY", "").strip()
    if fallback:
        return fallback
    return "buddy-dev-secret"


def hmac_sha256(secret_value: str, payload: str):
    return hashlib.sha256((secret_value + "::" + payload).encode("utf-8")).hexdigest()


def sign_value(payload: str):
    signature = hmac_sha256(get_session_secret(), payload)
    return f"{payload}.{signature}"


def verify_signed_value(value: str):
    if not value or "." not in value:
        return None
    payload, signature = value.rsplit(".", 1)
    expected = hmac_sha256(get_session_secret(), payload)
    if not secrets.compare_digest(signature, expected):
        return None
    return payload


def encode_cookie_value(raw: str):
    encoded = base64.urlsafe_b64encode((raw or "").encode("utf-8")).decode("utf-8").rstrip("=")
    return sign_value(encoded)


def decode_cookie_value(value: str):
    payload = verify_signed_value(value)
    if not payload:
        return None
    padded = payload + "=" * (-len(payload) % 4)
    try:
        return base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8", errors="ignore")
    except Exception:
        return None


def is_cloud_run():
    return bool(os.getenv("K_SERVICE"))


def gcp_metadata_access_token():
    req = Request("http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token")
    req.add_header("Metadata-Flavor", "Google")
    with urllib.request.urlopen(req, timeout=5) as response:
        data = json.loads(response.read().decode("utf-8"))
        return data.get("access_token")


def firestore_project_id():
    value = get_runtime_env("FIRESTORE_PROJECT_ID", "").strip()
    if value:
        return value
    value = get_runtime_env("GOOGLE_CLOUD_PROJECT", "").strip()
    if value:
        return value
    value = get_runtime_env("GCP_PROJECT", "").strip()
    return value


def firestore_collection():
    return get_runtime_env("FIRESTORE_GMAIL_COLLECTION", "gmail_tokens").strip() or "gmail_tokens"


def firestore_headers():
    access_token = gcp_metadata_access_token()
    return {"Authorization": f"Bearer {access_token}"}


def firestore_doc_url(doc_id: str):
    project_id = firestore_project_id()
    return f"https://firestore.googleapis.com/v1/projects/{quote(project_id)}/databases/(default)/documents/{quote(firestore_collection())}/{quote(doc_id)}"


def firestore_doc_id_for_email(email: str):
    return stable_uuid((email or "").strip().lower())


def firestore_write_tokens(email: str, tokens: dict):
    url = firestore_doc_url(firestore_doc_id_for_email(email))
    payload = {
        "fields": {
            "email": {"stringValue": (email or "").strip()},
            "tokensJson": {"stringValue": json.dumps(tokens or {}, ensure_ascii=False)},
            "updatedAt": {"timestampValue": utc_now_iso()},
        }
    }
    request_json(url, method="PATCH", headers=firestore_headers(), payload=payload, timeout=15)


def firestore_read_tokens(email: str):
    url = firestore_doc_url(firestore_doc_id_for_email(email))
    data = request_json(url, method="GET", headers=firestore_headers(), timeout=15)
    fields = data.get("fields", {}) or {}
    tokens_raw = ((fields.get("tokensJson") or {}).get("stringValue") or "").strip()
    if not tokens_raw:
        return {}
    return json.loads(tokens_raw)


def firestore_delete_tokens(email: str):
    url = firestore_doc_url(firestore_doc_id_for_email(email))
    request_json(url, method="DELETE", headers=firestore_headers(), timeout=15)


def local_tokens_map():
    if not GMAIL_TOKEN_FILE.exists():
        return {}
    try:
        data = json.loads(GMAIL_TOKEN_FILE.read_text(encoding="utf-8") or "{}")
    except Exception:
        return {}
    if isinstance(data, dict) and ("access_token" in data or "refresh_token" in data):
        return {"__default__": data}
    return data if isinstance(data, dict) else {}


def save_local_tokens_map(tokens_by_user: dict):
    GMAIL_TOKEN_FILE.write_text(json.dumps(tokens_by_user or {}, ensure_ascii=False), encoding="utf-8")


def gmail_store_tokens(email: str, tokens: dict):
    email = (email or "").strip()
    if not email:
        return
    if is_cloud_run() and firestore_project_id():
        firestore_write_tokens(email, tokens or {})
        return
    tokens_by_user = local_tokens_map()
    tokens_by_user[email] = tokens or {}
    save_local_tokens_map(tokens_by_user)


def gmail_load_tokens(email: str):
    email = (email or "").strip()
    if not email:
        return {}
    if is_cloud_run() and firestore_project_id():
        try:
            return firestore_read_tokens(email)
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return {}
            raise
    tokens_by_user = local_tokens_map()
    if email in tokens_by_user:
        return tokens_by_user.get(email) or {}
    return tokens_by_user.get("__default__") or {}


def gmail_delete_tokens(email: str):
    email = (email or "").strip()
    if not email:
        return
    if is_cloud_run() and firestore_project_id():
        try:
            firestore_delete_tokens(email)
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
        return
    tokens_by_user = local_tokens_map()
    if email in tokens_by_user:
        tokens_by_user.pop(email, None)
        save_local_tokens_map(tokens_by_user)


def gmail_client_config():
    client_id = get_runtime_env("GMAIL_CLIENT_ID")
    client_secret = get_runtime_env("GMAIL_CLIENT_SECRET")
    redirect_uri = get_runtime_env("GMAIL_REDIRECT_URI", "http://127.0.0.1:8000/api/mail2artifact/gmail/oauth/callback")
    return {"clientId": client_id, "clientSecret": client_secret, "redirectUri": redirect_uri}


def build_oauth_state():
    payload = json.dumps({"nonce": secrets.token_urlsafe(16), "ts": int(datetime.now(timezone.utc).timestamp())}, separators=(",", ":"))
    encoded = base64.urlsafe_b64encode(payload.encode("utf-8")).decode("utf-8").rstrip("=")
    return sign_value(encoded)


def verify_oauth_state(state: str, max_age_seconds: int = 15 * 60):
    decoded = verify_signed_value(state or "")
    if not decoded:
        return {"ok": False, "error": "Invalid OAuth state. Retry authorization."}
    padded = decoded + "=" * (-len(decoded) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("utf-8")).decode("utf-8")
        data = json.loads(raw)
    except Exception:
        return {"ok": False, "error": "Invalid OAuth state. Retry authorization."}
    ts = int(data.get("ts", 0) or 0)
    now_ts = int(datetime.now(timezone.utc).timestamp())
    if ts <= 0 or (now_ts - ts) > max_age_seconds:
        return {"ok": False, "error": "OAuth state expired. Retry authorization."}
    return {"ok": True}


def gmail_build_auth_url():
    cfg = gmail_client_config()
    if not cfg["clientId"]:
        return {"error": "Missing GMAIL_CLIENT_ID in .env"}
    state = build_oauth_state()
    params = {
        "client_id": cfg["clientId"],
        "redirect_uri": cfg["redirectUri"],
        "response_type": "code",
        "scope": "openid email profile https://www.googleapis.com/auth/gmail.readonly",
        "access_type": "offline",
        "prompt": "consent",
        "state": state,
        "include_granted_scopes": "true",
    }
    return {"url": "https://accounts.google.com/o/oauth2/v2/auth?" + urlencode(params)}


def gmail_exchange_code(code: str):
    cfg = gmail_client_config()
    if not cfg["clientId"] or not cfg["clientSecret"]:
        return {"error": "Missing GMAIL_CLIENT_ID or GMAIL_CLIENT_SECRET in .env"}
    payload = urlencode({
        "code": code,
        "client_id": cfg["clientId"],
        "client_secret": cfg["clientSecret"],
        "redirect_uri": cfg["redirectUri"],
        "grant_type": "authorization_code",
    }).encode("utf-8")
    req = Request("https://oauth2.googleapis.com/token", method="POST", data=payload)
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
            expires_in = int(data.get("expires_in", 0) or 0)
            data["expires_at"] = int(datetime.now(timezone.utc).timestamp()) + expires_in
            return {"tokens": data}
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="ignore")
        return {"error": f"Token exchange failed (HTTP {error.code}): {body[:400]}"}
    except Exception as error:
        return {"error": f"Token exchange failed: {error}"}


def gmail_refresh_token(tokens: dict):
    cfg = gmail_client_config()
    refresh_token = (tokens or {}).get("refresh_token")
    if not refresh_token:
        return {"error": "Missing refresh_token. Re-authorize Gmail."}
    payload = urlencode({
        "client_id": cfg["clientId"],
        "client_secret": cfg["clientSecret"],
        "refresh_token": refresh_token,
        "grant_type": "refresh_token",
    }).encode("utf-8")
    req = Request("https://oauth2.googleapis.com/token", method="POST", data=payload)
    req.add_header("Content-Type", "application/x-www-form-urlencoded")
    try:
        with urllib.request.urlopen(req, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
            tokens["access_token"] = data.get("access_token")
            expires_in = int(data.get("expires_in", 0) or 0)
            tokens["expires_at"] = int(datetime.now(timezone.utc).timestamp()) + expires_in
            return {"tokens": tokens}
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="ignore")
        return {"error": f"Token refresh failed (HTTP {error.code}): {body[:400]}"}
    except Exception as error:
        return {"error": f"Token refresh failed: {error}"}


def gmail_get_access_token(email: str):
    tokens = gmail_load_tokens(email)
    access = tokens.get("access_token")
    expires_at = int(tokens.get("expires_at", 0) or 0)
    now_ts = int(datetime.now(timezone.utc).timestamp())
    if access and (expires_at == 0 or now_ts < (expires_at - 60)):
        return {"accessToken": access}
    if tokens.get("refresh_token"):
        refreshed = gmail_refresh_token(tokens)
        if refreshed.get("error"):
            return {"error": refreshed["error"]}
        gmail_store_tokens(email, refreshed["tokens"])
        return {"accessToken": refreshed["tokens"].get("access_token")}
    return {"error": "Gmail not authorized"}


def gmail_api_request(path: str, access_token: str):
    req = Request("https://www.googleapis.com/gmail/v1" + path)
    req.add_header("Authorization", f"Bearer {access_token}")
    with urllib.request.urlopen(req, timeout=25) as response:
        return json.loads(response.read().decode("utf-8"))


def gmail_decode_body(data: str):
    if not data:
        return ""
    padded = data + "=" * (-len(data) % 4)
    try:
        raw = base64.urlsafe_b64decode(padded.encode("utf-8"))
        return raw.decode("utf-8", errors="ignore")
    except Exception:
        return ""


def gmail_extract_text(payload: dict):
    if not payload:
        return ""
    mime = payload.get("mimeType", "")
    body = payload.get("body", {}) or {}
    if mime == "text/plain":
        return gmail_decode_body(body.get("data", ""))
    if mime == "text/html":
        html_text = gmail_decode_body(body.get("data", ""))
        return re.sub(r"<[^>]+>", " ", html_text)
    parts = payload.get("parts", []) or []
    text_plain = ""
    text_html = ""
    for part in parts:
        part_text = gmail_extract_text(part)
        if part.get("mimeType") == "text/plain" and part_text:
            text_plain += part_text + "\n"
        elif part.get("mimeType") == "text/html" and part_text:
            text_html += part_text + "\n"
        else:
            if part_text:
                text_plain += part_text + "\n"
    return (text_plain or text_html).strip()


def gmail_parse_headers(headers: list[dict]):
    result = {}
    for item in headers or []:
        name = (item.get("name") or "").lower()
        value = item.get("value") or ""
        if name:
            result[name] = value
    return result


def gmail_get_profile_email(access_token: str):
    profile = gmail_api_request("/users/me/profile", access_token)
    return (profile.get("emailAddress") or "").strip()


def gmail_threads_search(query: str, user_email: str, limit: int = 3):
    token = gmail_get_access_token(user_email)
    if token.get("error"):
        auth = gmail_build_auth_url()
        return {"error": token["error"], "authUrl": auth.get("url"), "threads": []}
    access = token.get("accessToken")
    q = query.strip() if query else 'subject:"MOM"'
    threads_data = gmail_api_request(f"/users/me/threads?maxResults={limit}&q={quote(q)}", access)
    threads = []
    for item in threads_data.get("threads", []) or []:
        thread_id = item.get("id")
        if not thread_id:
            continue
        thread = gmail_api_request(f"/users/me/threads/{thread_id}?format=full", access)
        messages = []
        subject = ""
        last_ts = 0
        for msg in thread.get("messages", []) or []:
            payload = msg.get("payload", {}) or {}
            headers = gmail_parse_headers(payload.get("headers", []) or [])
            subj = headers.get("subject", "")
            if subj and not subject:
                subject = subj
            internal = int(msg.get("internalDate", 0) or 0)
            if internal > last_ts:
                last_ts = internal
            from_value = headers.get("from", "")
            date_value = headers.get("date", "")
            snippet = msg.get("snippet", "")
            body_text = gmail_extract_text(payload)
            messages.append({
                "id": msg.get("id"),
                "from": from_value,
                "date": date_value,
                "snippet": snippet,
                "body": body_text,
            })
        last_date = datetime.fromtimestamp(last_ts / 1000, tz=timezone.utc).strftime("%Y-%m-%d") if last_ts else ""
        threads.append({
            "id": thread_id,
            "subject": subject or "(no subject)",
            "snippet": thread.get("snippet", ""),
            "lastDate": last_date,
            "messages": messages,
        })
    return {"threads": threads}


def mail2artifact_format_instructions(artifact_type: str, custom_format: str):
    if artifact_type == "prd":
        return "Produce a PRD in Markdown with sections: Executive Summary, Stakeholders, KPIs, User Personas, Functional Requirements (FR-1, FR-2,...), Non-Functional Requirements, Edge Cases, Out of Scope, Action Matrix (Owner, Due Date, Item)."
    if artifact_type == "user_stories":
        return "Produce User Stories in Markdown. For each story include: Title, As a/I want/So that, Priority, Story Points, and Gherkin Acceptance Criteria with Given/When/Then scenarios. Add Edge Cases where relevant."
    if artifact_type == "tech_spec":
        return "Produce a Technical Specification in Markdown: Architecture Overview, Key Tradeoffs, APIs (endpoints + request/response), Data Schemas, Security Considerations, Observability, Rollout Plan."
    if artifact_type == "exec_mom":
        return "Produce an Executive MOM Summary in Markdown: Decisions, Open Risks, and an Action Items table (Owner, Action, Due Date). Keep it concise."
    if artifact_type == "jira_matrix":
        return "Produce a Jira Backlog Matrix in Markdown: Epics with child Tasks/Sub-tasks, estimates, and priorities. Format as tables where possible."
    if artifact_type == "custom":
        return custom_format or "Produce a custom Markdown artifact according to the provided instructions."
    return "Produce a structured Markdown artifact."


def mail2artifact_audience_style(audience: str):
    if audience == "ba_po":
        return "Write in a BA/Product Owner tone: clear scope, measurable outcomes, and structured requirements."
    if audience == "eng":
        return "Write for engineers: explicit assumptions, interfaces, edge cases, and implementation details."
    if audience == "csuite":
        return "Write for C-Suite: concise summary, decisions, risks, KPIs, and investment framing."
    if audience == "qa":
        return "Write for QA: testable acceptance criteria, scenarios, negative cases, and traceability."
    return "Write in a professional tone."


def openrouter_generate_markdown(messages: list[dict], artifact_type: str, audience: str, guidelines: str, custom_format: str):
    api_key = get_runtime_env("OPENROUTER_API_KEY")
    if not api_key:
        return {"markdown": "", "aiModel": None, "aiError": "Missing OPENROUTER_API_KEY"}

    formatted_messages = []
    for index, msg in enumerate(messages[:25], 1):
        formatted_messages.append(
            f"Email {index}:\nFrom: {msg.get('from','')}\nDate: {msg.get('date','')}\nSnippet: {msg.get('snippet','')}\nBody:\n{msg.get('body','')}\n"
        )
    corpus = "\n---\n".join(formatted_messages)

    system_prompt = "You are Mail2Artifact (TransMail AI), an AI Business Analyst & Product Manager assistant. You transform email threads into software engineering artifacts. Output must be Markdown only."
    user_prompt = (
        "Input email thread messages:\n"
        f"{corpus}\n\n"
        f"Artifact type: {artifact_type}\n"
        f"Audience: {audience}\n"
        f"Style: {mail2artifact_audience_style(audience)}\n"
        f"Format requirements: {mail2artifact_format_instructions(artifact_type, custom_format)}\n"
        f"Additional guidelines: {guidelines or 'None'}\n\n"
        "Generate the artifact now. Do not include any preamble."
    )

    candidate_models = [
        "openai/gpt-oss-20b:free",
        "moonshotai/kimi-k2:free",
        "openrouter/auto",
    ]

    last_error = None
    print("========== OPENROUTER MAIL2ARTIFACT GENERATE ==========")
    for model_name in candidate_models:
        request_data = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 1800,
        }
        print("Model:", model_name)
        request = Request("https://openrouter.ai/api/v1/chat/completions")
        request.add_header("Authorization", f"Bearer {api_key}")
        request.add_header("Content-Type", "application/json")
        request.add_header("HTTP-Referer", "http://127.0.0.1:8000")
        request.add_header("X-Title", "Buddy App")
        request.data = json.dumps(request_data).encode("utf-8")
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                raw_body = response.read().decode("utf-8")
                print("Status:", response.status)
                result = json.loads(raw_body)
                text = result["choices"][0]["message"]["content"]
                return {"markdown": text, "aiModel": model_name, "aiError": None}
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="ignore")
            print("Error:", error.code, body[:400])
            last_error = f"Model {model_name} failed: HTTP {error.code} {body[:400]}"
        except Exception as error:
            print("Error:", str(error))
            last_error = f"Model {model_name} failed: {error}"
    return {"markdown": "", "aiModel": None, "aiError": last_error or "unknown_openrouter_error"}


def openrouter_refine_markdown(markdown: str, instruction: str):
    api_key = get_runtime_env("OPENROUTER_API_KEY")
    if not api_key:
        return {"markdown": "", "aiModel": None, "aiError": "Missing OPENROUTER_API_KEY"}

    system_prompt = "You are Mail2Artifact (TransMail AI). You refine an existing Markdown artifact based on instructions. Output must be Markdown only."
    user_prompt = (
        "Current Markdown artifact:\n"
        f"{markdown}\n\n"
        f"Refinement instruction:\n{instruction}\n\n"
        "Return the updated Markdown. Do not include any preamble."
    )
    candidate_models = [
        "openai/gpt-oss-20b:free",
        "moonshotai/kimi-k2:free",
        "openrouter/auto",
    ]

    last_error = None
    print("========== OPENROUTER MAIL2ARTIFACT REFINE ==========")
    for model_name in candidate_models:
        request_data = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.2,
            "max_tokens": 1800,
        }
        print("Model:", model_name)
        request = Request("https://openrouter.ai/api/v1/chat/completions")
        request.add_header("Authorization", f"Bearer {api_key}")
        request.add_header("Content-Type", "application/json")
        request.add_header("HTTP-Referer", "http://127.0.0.1:8000")
        request.add_header("X-Title", "Buddy App")
        request.data = json.dumps(request_data).encode("utf-8")
        try:
            with urllib.request.urlopen(request, timeout=25) as response:
                raw_body = response.read().decode("utf-8")
                print("Status:", response.status)
                result = json.loads(raw_body)
                text = result["choices"][0]["message"]["content"]
                return {"markdown": text, "aiModel": model_name, "aiError": None}
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", errors="ignore")
            print("Error:", error.code, body[:400])
            last_error = f"Model {model_name} failed: HTTP {error.code} {body[:400]}"
        except Exception as error:
            print("Error:", str(error))
            last_error = f"Model {model_name} failed: {error}"
    return {"markdown": markdown, "aiModel": None, "aiError": last_error or "unknown_openrouter_error"}


def retrieve_knowledge(question: str, config: dict):
    spaces = config.get("spaces", [])
    if not spaces:
        return {"chunks": [], "method": "none"}

    weaviate_results = search_weaviate(question, DEFAULT_RETRIEVAL_LIMIT)
    if weaviate_results:
        return {"chunks": weaviate_results, "method": "weaviate"}

    qdrant_results = search_qdrant(question, DEFAULT_RETRIEVAL_LIMIT)
    if qdrant_results:
        return {"chunks": qdrant_results, "method": "qdrant"}

    return {"chunks": search_local_chunks(question, spaces, DEFAULT_RETRIEVAL_LIMIT), "method": "local"}


def sync_chunks_to_vector_store(chunks: list[dict], old_chunk_ids: list[str] | None = None):
    settings = vector_store_settings()
    if settings["provider"] == "qdrant":
        return sync_chunks_to_qdrant(chunks, old_chunk_ids=old_chunk_ids)
    if settings["provider"] == "weaviate":
        return sync_chunks_to_weaviate(chunks)
    return {"status": "disabled", "indexedCount": 0, "message": "Vector store is not configured"}


def build_indexed_space(domain: str, space_key: str, email: str, pages: list[dict], previous_chunks: list[dict] | None = None):
    clean_domain = normalize_domain(domain)
    clean_space_key = normalize_space_key(space_key)
    computed_space_id = build_space_id(clean_domain, clean_space_key)
    space = normalize_space({
        "id": computed_space_id,
        "domain": clean_domain,
        "spaceKey": clean_space_key,
        "email": email,
        "pages": pages,
        "lastSyncedAt": utc_now_iso(),
    })
    space["chunks"] = build_chunks_for_space(space)
    space["chunkCount"] = len(space["chunks"])
    old_chunk_ids = [chunk.get("id", "") for chunk in (previous_chunks or []) if chunk.get("id")]
    space["vectorSync"] = sync_chunks_to_vector_store(space["chunks"], old_chunk_ids=old_chunk_ids)
    return space


class BuddyHandler(BaseHTTPRequestHandler):
    def is_secure_request(self):
        proto = (self.headers.get("X-Forwarded-Proto") or "").lower()
        if proto:
            return proto == "https"
        return False

    def cookie_map(self):
        raw = self.headers.get("Cookie") or ""
        result = {}
        for part in raw.split(";"):
            part = part.strip()
            if not part or "=" not in part:
                continue
            key, value = part.split("=", 1)
            result[key.strip()] = value.strip()
        return result

    def get_cookie(self, name: str):
        return self.cookie_map().get(name)

    def current_gmail_user(self):
        raw = self.get_cookie("buddy_gmail_user")
        return decode_cookie_value(raw) if raw else None

    def set_cookie_header(self, name: str, value: str, *, max_age: int | None = None):
        parts = [f"{name}={value}", "Path=/", "SameSite=Lax", "HttpOnly"]
        if max_age is not None:
            parts.append(f"Max-Age={int(max_age)}")
        if self.is_secure_request():
            parts.append("Secure")
        self.send_header("Set-Cookie", "; ".join(parts))

    def clear_cookie_header(self, name: str):
        self.send_header("Set-Cookie", f"{name}=; Path=/; Max-Age=0; SameSite=Lax; HttpOnly")

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path in ["/", "/index.html"]:
            self.serve_file(STATIC_DIR / "index.html")
            return
        if parsed.path.startswith("/api/health"):
            self.send_json({
                "status": "ok",
                "service": "buddy-app",
                "features": ["knowledge-navigator", "mom-generator", "hr-policy-chatbot", "new-joiner-buddy"],
            })
            return
        if parsed.path == "/api/admin/confluence/config":
            config = load_config()
            spaces = list_space_summaries(config)
            self.send_json({
                "configured": bool(spaces),
                "spaceCount": len(spaces),
                "spaces": spaces,
                "openrouterConfigured": bool(get_runtime_env("OPENROUTER_API_KEY")),
                "vectorStore": vector_store_summary(),
            })
            return
        if parsed.path == "/api/mail2artifact/gmail/auth-url":
            auth = gmail_build_auth_url()
            if auth.get("error"):
                self.send_json({"error": auth["error"]}, status=400)
                return
            self.send_json({"url": auth["url"]})
            return
        if parsed.path == "/api/mail2artifact/gmail/status":
            email = self.current_gmail_user()
            self.send_json({"connected": bool(email), "email": email})
            return
        if parsed.path == "/api/mail2artifact/gmail/oauth/callback":
            query = parse_qs(parsed.query or "")
            state = (query.get("state", [""]) or [""])[0]
            code = (query.get("code", [""]) or [""])[0]
            state_check = verify_oauth_state(state)
            if not state_check.get("ok"):
                self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write((state_check.get("error") or "Invalid OAuth state. Retry authorization.").encode("utf-8"))
                return
            if not code:
                self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"Missing OAuth code. Retry authorization.")
                return
            exchanged = gmail_exchange_code(code)
            if exchanged.get("error"):
                self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(exchanged["error"].encode("utf-8"))
                return
            tokens = exchanged.get("tokens") or {}
            access = (tokens.get("access_token") or "").strip()
            if not access:
                self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"Missing access token from Google OAuth exchange.")
                return
            try:
                email = gmail_get_profile_email(access)
            except Exception as error:
                self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(f"Failed to fetch Gmail profile: {error}".encode("utf-8"))
                return
            if not email:
                self.send_response(400)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.end_headers()
                self.wfile.write(b"Could not determine Gmail user email.")
                return
            gmail_store_tokens(email, tokens)
            self.send_response(200)
            self.set_cookie_header("buddy_gmail_user", encode_cookie_value(email), max_age=60 * 60 * 24 * 30)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(
                b"<!doctype html><html><head><meta charset='utf-8'/><title>Gmail connected</title></head>"
                b"<body style='font-family:system-ui, -apple-system, Segoe UI, Arial; padding:24px;'>"
                b"<h2>Gmail connected</h2>"
                b"<p>You can close this tab and return to Buddy.</p>"
                b"<script>try{window.close();}catch(e){}; setTimeout(()=>{window.location.href='/'}, 1200);</script>"
                b"</body></html>"
            )
            return
        if parsed.path.startswith("/api/"):
            self.send_json({"error": "unsupported endpoint"}, status=404)
            return
        if parsed.path.startswith("/"):
            file_path = STATIC_DIR / parsed.path.lstrip("/")
            if file_path.exists() and file_path.is_file():
                self.serve_file(file_path)
                return
        self.send_json({"error": "not found"}, status=404)

    def do_POST(self):
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length else "{}"
        try:
            payload = json.loads(body) if body else {}
        except json.JSONDecodeError:
            self.send_json({"error": "invalid json"}, status=400)
            return

        if parsed.path == "/api/admin/confluence/space":
            domain = payload.get("domain", "").strip()
            space_key = payload.get("spaceKey", "").strip()
            email = payload.get("email", "").strip()
            token = payload.get("token", "").strip()

            if not all([domain, space_key, email, token]):
                missing = []
                if not domain:
                    missing.append("domain")
                if not space_key:
                    missing.append("spaceKey")
                if not email:
                    missing.append("email")
                if not token:
                    missing.append("token")
                self.send_json({"error": f"Missing Confluence fields: {', '.join(missing)}"}, status=400)
                return

            result = fetch_confluence_pages(domain, space_key, email, token)
            if result.get("error"):
                self.send_json({"error": result["error"]}, status=400)
                return

            config = load_config()
            existing_space = next(
                (space for space in config.get("spaces", []) if space.get("id") == build_space_id(normalize_domain(domain), normalize_space_key(space_key))),
                None,
            )
            new_space = build_indexed_space(
                domain,
                space_key,
                email,
                result.get("pages", []),
                previous_chunks=(existing_space or {}).get("chunks", []),
            )
            config["spaces"] = [
                space for space in config.get("spaces", [])
                if space.get("id") != new_space["id"]
            ] + [new_space]
            save_config(config)

            self.send_json({
                "configured": True,
                "pageCount": new_space["pageCount"],
                "chunkCount": new_space["chunkCount"],
                "spaceCount": len(config.get("spaces", [])),
                "spaces": list_space_summaries(config),
                "openrouterConfigured": bool(get_runtime_env("OPENROUTER_API_KEY")),
                "vectorStore": vector_store_summary(),
                "vectorSync": new_space.get("vectorSync", {}),
                "message": "Confluence space saved and indexed successfully",
            })
            return

        if parsed.path == "/api/admin/confluence/space/resync":
            space_id = payload.get("spaceId", "").strip()
            token = payload.get("token", "").strip()
            config = load_config()
            existing_space = next((space for space in config.get("spaces", []) if space.get("id") == space_id), None)
            if existing_space is None:
                self.send_json({"error": "Confluence space not found"}, status=404)
                return
            if not token:
                self.send_json({"error": "Confluence API token is required for re-sync"}, status=400)
                return

            result = fetch_confluence_pages(
                existing_space.get("domain", ""),
                existing_space.get("spaceKey", ""),
                existing_space.get("email", ""),
                token,
            )
            if result.get("error"):
                self.send_json({"error": result["error"]}, status=400)
                return

            refreshed_space = build_indexed_space(
                existing_space.get("domain", ""),
                existing_space.get("spaceKey", ""),
                existing_space.get("email", ""),
                result.get("pages", []),
                previous_chunks=existing_space.get("chunks", []),
            )
            config["spaces"] = [
                space for space in config.get("spaces", [])
                if space.get("id") != refreshed_space["id"]
            ] + [refreshed_space]
            save_config(config)
            self.send_json({
                "configured": True,
                "pageCount": refreshed_space["pageCount"],
                "chunkCount": refreshed_space["chunkCount"],
                "spaceCount": len(config.get("spaces", [])),
                "spaces": list_space_summaries(config),
                "openrouterConfigured": bool(get_runtime_env("OPENROUTER_API_KEY")),
                "vectorStore": vector_store_summary(),
                "vectorSync": refreshed_space.get("vectorSync", {}),
                "message": "Confluence space re-synced successfully",
            })
            return

        if parsed.path == "/api/admin/confluence/space/delete":
            space_id = payload.get("spaceId", "").strip()
            config = load_config()
            remaining_spaces = [
                space for space in config.get("spaces", [])
                if space.get("id") != space_id
            ]
            if len(remaining_spaces) == len(config.get("spaces", [])):
                self.send_json({"error": "Confluence space not found"}, status=404)
                return
            config["spaces"] = remaining_spaces
            save_config(config)
            self.send_json({
                "configured": bool(remaining_spaces),
                "spaceCount": len(remaining_spaces),
                "spaces": list_space_summaries(config),
                "openrouterConfigured": bool(get_runtime_env("OPENROUTER_API_KEY")),
                "vectorStore": vector_store_summary(),
                "message": "Confluence space deleted successfully",
            })
            return

        if parsed.path == "/api/admin/openrouter/config":
            openrouter_api_key = payload.get("openrouterApiKey", "").strip()
            if not openrouter_api_key:
                self.send_json({"error": "Missing OpenRouter API key"}, status=400)
                return

            persist_secret("OPENROUTER_API_KEY", openrouter_api_key)
            config = load_config()
            save_config(config)
            self.send_json({
                "configured": bool(config.get("spaces")),
                "openrouterConfigured": True,
                "spaceCount": len(config.get("spaces", [])),
                "spaces": list_space_summaries(config),
                "vectorStore": vector_store_summary(),
                "message": "OpenRouter API key saved successfully",
            })
            return

        if parsed.path == "/api/mail2artifact/demo/search":
            query = (payload.get("query") or "").strip()
            self.send_json({"threads": mail2artifact_demo_search(query)})
            return

        if parsed.path == "/api/mail2artifact/gmail/search":
            query = (payload.get("query") or "").strip()
            email = self.current_gmail_user()
            if not email:
                auth = gmail_build_auth_url()
                self.send_json({"error": "Gmail not authorized", "authUrl": auth.get("url")}, status=401)
                return
            result = gmail_threads_search(query, email, limit=3)
            if result.get("error"):
                status = 401 if result.get("authUrl") else 400
                self.send_json({"error": result["error"], "authUrl": result.get("authUrl")}, status=status)
                return
            self.send_json({"threads": result.get("threads", [])})
            return

        if parsed.path == "/api/mail2artifact/gmail/disconnect":
            email = self.current_gmail_user()
            if email:
                gmail_delete_tokens(email)
            self.send_response(200)
            self.clear_cookie_header("buddy_gmail_user")
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps({"ok": True}).encode("utf-8"))
            return

        if parsed.path == "/api/mail2artifact/generate":
            messages = payload.get("messages") or []
            artifact_type = (payload.get("artifactType") or "prd").strip()
            audience = (payload.get("audience") or "ba_po").strip()
            guidelines = (payload.get("guidelines") or "").strip()
            custom_format = (payload.get("customFormat") or "").strip()
            if not isinstance(messages, list) or not messages:
                self.send_json({"error": "Missing messages"}, status=400)
                return
            result = openrouter_generate_markdown(messages, artifact_type, audience, guidelines, custom_format)
            if result.get("aiError"):
                self.send_json({"markdown": result.get("markdown", ""), "aiModel": result.get("aiModel"), "aiError": result.get("aiError")}, status=200)
                return
            self.send_json({"markdown": result.get("markdown", ""), "aiModel": result.get("aiModel"), "aiError": None}, status=200)
            return

        if parsed.path == "/api/mail2artifact/refine":
            markdown = (payload.get("markdown") or "").strip()
            instruction = (payload.get("instruction") or "").strip()
            if not markdown:
                self.send_json({"error": "Missing markdown"}, status=400)
                return
            if not instruction:
                self.send_json({"error": "Missing instruction"}, status=400)
                return
            result = openrouter_refine_markdown(markdown, instruction)
            self.send_json({"markdown": result.get("markdown", markdown), "aiModel": result.get("aiModel"), "aiError": result.get("aiError")}, status=200)
            return

        if parsed.path == "/api/knowledge/query":
            try:
                question = (payload.get("question", "") or payload.get("query", "")).strip()
                config = load_config()
                if not config.get("spaces"):
                    matches = find_best_match(question, CONFLUENCE_DOCS)
                    self.send_json({
                        "answer": "No Confluence spaces configured. Please add one or more Confluence spaces in the ADMIN settings first.",
                        "confidence": 0.3,
                        "source": "demo",
                        "retrievalMethod": "demo",
                        "sources": [
                            {
                                "title": doc.get("title", "Untitled"),
                                "excerpt": doc.get("summary", "No summary available"),
                                "url": doc.get("url", "#"),
                                "relevance": 0.5,
                            }
                            for doc in matches
                        ],
                    })
                    return

                retrieval = retrieve_knowledge(question, config)
                top_chunks = retrieval.get("chunks", [])

                if not top_chunks:
                    self.send_json({
                        "answer": "No matching indexed content found in your saved Confluence spaces for this question. Re-sync the space after fetching more page content.",
                        "confidence": 0.1,
                        "source": "confluence",
                        "retrievalMethod": retrieval.get("method", "local"),
                        "sources": [],
                    })
                    return

                openrouter_key = get_runtime_env("OPENROUTER_API_KEY")
                openrouter_result = query_openrouter(question, top_chunks, openrouter_key)
                ai_answer = openrouter_result.get("answer")
                ai_error = openrouter_result.get("error")
                ai_model = openrouter_result.get("model")
                if ai_answer:
                    answer_text = ai_answer
                else:
                    answer_lines = ["Based on the indexed Confluence content, here are the most relevant excerpts:"]
                    for chunk in top_chunks:
                        answer_lines.append(
                            f"- [{chunk.get('spaceName', 'Confluence')}] {chunk.get('title', 'Untitled')}: {chunk.get('text', '')[:220]}..."
                        )
                    answer_text = "\n".join(answer_lines)

                confidence = min(0.95, max(chunk.get("score", 0.0) for chunk in top_chunks))
                self.send_json({
                    "answer": answer_text,
                    "confidence": confidence,
                    "source": "confluence",
                    "retrievalMethod": retrieval.get("method", "local"),
                    "aiUsed": bool(ai_answer),
                    "aiModel": ai_model,
                    "aiError": ai_error if not ai_answer else None,
                    "sources": [
                        {
                            "title": chunk.get("title", "Untitled"),
                            "excerpt": chunk.get("text", "")[:180],
                            "url": canonicalize_confluence_url(chunk.get("url", "#")),
                            "relevance": chunk.get("score", 0.0),
                            "spaceName": chunk.get("spaceName", "Confluence"),
                        }
                        for chunk in top_chunks
                    ],
                })
                return
            except Exception as error:
                raise

        if parsed.path == "/api/mom/generate":
            subject = payload.get("subject", "")
            mode = payload.get("mode", "custom prompt")
            prompt = payload.get("prompt", "")
            selected = next((item for item in MOM_DATA if item.get("mode") == mode), None) or MOM_DATA[0]
            generated = selected.get("template", "").format(
                subject=subject or selected.get("subject", "Demo subject"),
                prompt=prompt or selected.get("prompt", ""),
            )
            self.send_json({
                "mode": mode,
                "subject": subject or selected.get("subject", "Demo subject"),
                "draft": generated,
                "source": "gmail-demo",
            })
            return

        if parsed.path == "/api/hr/query":
            question = payload.get("question", "")
            matches = find_best_match(question, HR_DATA)
            self.send_json({
                "answer": "This is the HR policy response layer for the demo knowledge base.",
                "matches": [
                    {
                        "title": doc.get("title", "Untitled"),
                        "summary": doc.get("summary", "No summary available"),
                    }
                    for doc in matches
                ],
            })
            return

        if parsed.path == "/api/joiner/guide":
            self.send_json({
                "name": payload.get("name", "New joiner"),
                "plan": JOINER_DATA,
            })
            return

        self.send_json({"error": "unsupported endpoint"}, status=404)

    def serve_file(self, file_path: Path):
        content_type = "text/html"
        if file_path.suffix == ".css":
            content_type = "text/css"
        elif file_path.suffix == ".js":
            content_type = "application/javascript"
        elif file_path.suffix == ".json":
            content_type = "application/json"
        try:
            content = file_path.read_bytes()
        except FileNotFoundError:
            self.send_response(404)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"not found")
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, payload, status=200):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


def main():
    host = os.getenv("HOST", "127.0.0.1")
    port = int(os.getenv("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), BuddyHandler)
    print(f"Buddy app listening on http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
