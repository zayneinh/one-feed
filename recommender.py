from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any
from xml.etree import ElementTree

import numpy as np
import requests
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


DATA_PATH = Path(__file__).parent / "data" / "content_catalog.json"
ENV_PATH = Path(__file__).parent / ".env"
REQUEST_TIMEOUT = 15
FETCH_BATCH_SIZE = 18
INITIAL_FEED_SIZE = 8
MAX_FEED_SIZE = 18
SUPPORTED_LANGUAGES = {
    "English": {"code": "en", "country": "US", "rss_hl": "en-US", "rss_ceid": "US:en", "itunes_lang": "en_us"},
    "Hindi": {"code": "hi", "country": "IN", "rss_hl": "hi-IN", "rss_ceid": "IN:hi", "itunes_lang": "en_us"},
    "Spanish": {"code": "es", "country": "ES", "rss_hl": "es-419", "rss_ceid": "ES:es", "itunes_lang": "en_us"},
    "French": {"code": "fr", "country": "FR", "rss_hl": "fr", "rss_ceid": "FR:fr", "itunes_lang": "en_us"},
    "German": {"code": "de", "country": "DE", "rss_hl": "de", "rss_ceid": "DE:de", "itunes_lang": "en_us"},
    "Japanese": {"code": "ja", "country": "JP", "rss_hl": "ja", "rss_ceid": "JP:ja", "itunes_lang": "ja_jp"},
    "Korean": {"code": "ko", "country": "KR", "rss_hl": "ko", "rss_ceid": "KR:ko", "itunes_lang": "en_us"},
}


def _load_env_file() -> None:
    if not ENV_PATH.exists():
        return

    for raw_line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("'").strip('"'))


_load_env_file()


@dataclass
class UserProfile:
    profile_name: str
    age_group: str
    occupation: str
    discovery_goal: str
    favorite_domains: list[str]
    favorite_genres: list[str]
    favorite_moods: list[str]
    preferred_language: str
    preferred_duration: str
    query: str


def load_local_catalog() -> list[dict[str, Any]]:
    if not DATA_PATH.exists():
        return []
    with DATA_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _normalize_text(value: Any) -> str:
    if isinstance(value, list):
        return " ".join(str(item) for item in value if item)
    return str(value or "").strip()


def _infer_mood(text: str) -> str:
    lowered = text.lower()
    mood_keywords = {
        "Inspiring": ["innovation", "leader", "startup", "future", "build", "success"],
        "Calm": ["calm", "ambient", "acoustic", "soft", "slow", "meditation"],
        "Energetic": ["dance", "workout", "fast", "upbeat", "comedy", "sport"],
        "Thoughtful": ["drama", "analysis", "story", "reflect", "character", "cinema"],
        "Curious": ["science", "space", "research", "explainer", "technology", "world"],
        "Serious": ["politics", "policy", "war", "market", "current affairs", "breaking"],
        "Nostalgic": ["retro", "classic", "archive", "memory", "old", "history"],
    }
    for mood, keywords in mood_keywords.items():
        if any(keyword in lowered for keyword in keywords):
            return mood
    return "Curious"


def _query_terms(profile: UserProfile) -> list[str]:
    raw_terms = (
        profile.favorite_genres
        + profile.favorite_domains
        + profile.favorite_moods
        + profile.query.split(",")
        + profile.query.split()
    )
    terms: list[str] = []
    for term in raw_terms:
        cleaned = str(term).strip().lower()
        if cleaned and cleaned not in terms and len(cleaned) > 2:
            terms.append(cleaned)
    return terms[:6] or ["technology"]


def _language_config(language: str) -> dict[str, str]:
    normalized = (language or "English").strip().title()
    return SUPPORTED_LANGUAGES.get(normalized, SUPPORTED_LANGUAGES["English"])


def _language_name_from_code(code: str) -> str:
    normalized = (code or "").strip().lower()
    reverse = {
        "en": "English",
        "hi": "Hindi",
        "es": "Spanish",
        "fr": "French",
        "de": "German",
        "ja": "Japanese",
        "ko": "Korean",
    }
    return reverse.get(normalized, code.title() if code else "English")


def _language_seed_terms(profile: UserProfile) -> dict[str, str]:
    language = profile.preferred_language.strip().title()
    generic_query = profile.query.strip() or "technology"
    language_terms = {
        "English": {
            "music": generic_query,
            "podcast": generic_query,
            "movie": generic_query,
            "news": generic_query,
            "video": generic_query,
        },
        "Hindi": {
            "music": "hindi songs bollywood",
            "podcast": "hindi podcast technology",
            "movie": "hindi cinema",
            "news": "technology india",
            "video": "hindi technology",
        },
        "Spanish": {
            "music": "musica en espanol",
            "podcast": "podcast tecnologia espanol",
            "movie": "cine espanol",
            "news": "tecnologia espanol",
            "video": "tecnologia espanol",
        },
        "French": {
            "music": "musique francaise",
            "podcast": "podcast technologie francais",
            "movie": "cinema francais",
            "news": "actualites technologie",
            "video": "technologie francais",
        },
        "German": {
            "music": "deutsche musik",
            "podcast": "podcast technologie deutsch",
            "movie": "deutscher film",
            "news": "technologie deutschland",
            "video": "technologie deutsch",
        },
        "Japanese": {
            "music": "japanese music",
            "podcast": "technology podcast japan",
            "movie": "japanese film",
            "news": "technology japan",
            "video": "technology japan",
        },
        "Korean": {
            "music": "korean music",
            "podcast": "technology podcast korea",
            "movie": "korean cinema",
            "news": "technology korea",
            "video": "technology korea",
        },
    }
    seeds = language_terms.get(language, language_terms["English"]).copy()
    if profile.favorite_genres:
        seeds["music"] = f"{profile.favorite_genres[0]} {seeds['music']}"
        seeds["movie"] = f"{profile.favorite_genres[0]} {seeds['movie']}"
    return seeds


def _normalize_itunes_item(item: dict[str, Any], domain: str, language_name: str) -> dict[str, Any]:
    title = item.get("trackName") or item.get("collectionName") or "Untitled"
    genre = item.get("primaryGenreName") or domain.title()
    description = item.get("shortDescription") or item.get("longDescription") or item.get("artistName") or title
    tags = item.get("genres") or [genre, domain.title()]
    duration_minutes = max(_safe_int(item.get("trackTimeMillis"), 1800000) // 60000, 1)
    url = (
        item.get("trackViewUrl")
        or item.get("collectionViewUrl")
        or item.get("artistViewUrl")
        or item.get("feedUrl")
        or ""
    )
    text_blob = " ".join([title, genre, description, " ".join(tags)])
    return {
        "id": f"itunes-{domain}-{item.get('trackId') or item.get('collectionId') or title}",
        "title": title,
        "domain": domain.title(),
        "genre": genre,
        "mood": _infer_mood(text_blob),
        "language": language_name,
        "duration_minutes": duration_minutes,
        "popularity": 78,
        "tags": tags,
        "description": description,
        "url": url,
        "source": "iTunes Search API",
    }


def _normalize_gdelt_item(item: dict[str, Any]) -> dict[str, Any]:
    title = item.get("title") or "Untitled article"
    description = item.get("domain") or title
    text_blob = " ".join([title, description, item.get("language", ""), item.get("sourcecountry", "")])
    genre = "Current Affairs"
    if "tech" in title.lower():
        genre = "Technology"
    elif "climate" in title.lower() or "environment" in title.lower():
        genre = "Environment"
    return {
        "id": f"gdelt-{item.get('url', title)}",
        "title": title,
        "domain": "News",
        "genre": genre,
        "mood": _infer_mood(text_blob),
        "language": item.get("language") or "English",
        "duration_minutes": 8,
        "popularity": 74,
        "tags": [item.get("domain", "news"), item.get("sourcecountry", "global"), genre],
        "description": description,
        "url": item.get("url", ""),
        "source": "GDELT DOC 2.0",
    }


def _normalize_archive_item(item: dict[str, Any]) -> dict[str, Any]:
    title = item.get("title") or "Untitled video"
    description = _normalize_text(item.get("description")) or title
    subject = _normalize_text(item.get("subject")) or "Open video"
    text_blob = " ".join([title, description, subject])
    return {
        "id": f"archive-video-{item.get('identifier', title)}",
        "title": title,
        "domain": "Video",
        "genre": "Education" if "science" in text_blob.lower() or "technology" in text_blob.lower() else "Entertainment",
        "mood": _infer_mood(text_blob),
        "language": "English",
        "duration_minutes": 12,
        "popularity": 68,
        "tags": [subject, item.get("mediatype", "video"), "archive"],
        "description": description,
        "url": f"https://archive.org/details/{item.get('identifier', '')}",
        "source": "Internet Archive",
    }


def _normalize_archive_movie_item(item: dict[str, Any]) -> dict[str, Any]:
    title = item.get("title") or "Untitled movie"
    description = _normalize_text(item.get("description")) or title
    subject = _normalize_text(item.get("subject")) or "Open movie"
    text_blob = " ".join([title, description, subject])
    genre = "Drama"
    if "science" in text_blob.lower() or "space" in text_blob.lower():
        genre = "Science Fiction"
    elif "sport" in text_blob.lower():
        genre = "Sports"
    elif "romance" in text_blob.lower():
        genre = "Romance"
    return {
        "id": f"archive-movie-{item.get('identifier', title)}",
        "title": title,
        "domain": "Movie",
        "genre": genre,
        "mood": _infer_mood(text_blob),
        "language": "English",
        "duration_minutes": 95,
        "popularity": 66,
        "tags": [subject, item.get("mediatype", "movie"), "archive", "film"],
        "description": description,
        "url": f"https://archive.org/details/{item.get('identifier', '')}",
        "source": "Internet Archive",
    }


def _normalize_google_news_item(item: dict[str, str]) -> dict[str, Any]:
    title = item.get("title") or "Untitled article"
    description = item.get("source") or title
    text_blob = " ".join([title, description])
    genre = "Current Affairs"
    lowered = text_blob.lower()
    if any(word in lowered for word in ["tech", "ai", "startup", "software"]):
        genre = "Technology"
    elif any(word in lowered for word in ["climate", "environment", "sustainability"]):
        genre = "Environment"
    elif any(word in lowered for word in ["market", "business", "economy"]):
        genre = "Business"
    return {
        "id": f"gnews-{item.get('link', title)}",
        "title": title,
        "domain": "News",
        "genre": genre,
        "mood": _infer_mood(text_blob),
        "language": _language_name_from_code(item.get("language") or "en"),
        "duration_minutes": 7,
        "popularity": 76,
        "tags": [genre, item.get("source", "news"), "rss"],
        "description": description,
        "url": item.get("link", ""),
        "source": "Google News RSS",
    }


def _normalize_newsapi_item(item: dict[str, Any]) -> dict[str, Any]:
    title = item.get("title") or "Untitled article"
    description = item.get("description") or item.get("source", {}).get("name") or title
    text_blob = " ".join([title, description])
    genre = "Current Affairs"
    lowered = text_blob.lower()
    if any(word in lowered for word in ["tech", "ai", "startup", "software"]):
        genre = "Technology"
    elif any(word in lowered for word in ["climate", "environment", "sustainability"]):
        genre = "Environment"
    elif any(word in lowered for word in ["market", "business", "economy"]):
        genre = "Business"
    return {
        "id": f"newsapi-{item.get('url', title)}",
        "title": title,
        "domain": "News",
        "genre": genre,
        "mood": _infer_mood(text_blob),
        "language": "English",
        "duration_minutes": 7,
        "popularity": 80,
        "tags": [genre, item.get("source", {}).get("name", "news"), "api"],
        "description": description,
        "url": item.get("url", ""),
        "source": "NewsAPI",
    }


def _normalize_tmdb_item(item: dict[str, Any]) -> dict[str, Any]:
    title = item.get("title") or item.get("name") or "Untitled movie"
    description = item.get("overview") or title
    genre = "Drama"
    lowered = description.lower()
    if any(word in lowered for word in ["space", "future", "science", "alien"]):
        genre = "Science Fiction"
    elif any(word in lowered for word in ["love", "romance", "relationship"]):
        genre = "Romance"
    elif any(word in lowered for word in ["sport", "team", "match"]):
        genre = "Sports"
    release_date = item.get("release_date") or ""
    original_language = str(item.get("original_language") or "en").lower()
    return {
        "id": f"tmdb-{item.get('id', title)}",
        "title": title,
        "domain": "Movie",
        "genre": genre,
        "mood": _infer_mood(" ".join([title, description])),
        "language": _language_name_from_code(original_language),
        "duration_minutes": 110,
        "popularity": min(int(float(item.get("popularity", 70))), 99) if item.get("popularity") is not None else 70,
        "tags": [genre, "movie", release_date[:4] or "recent"],
        "description": description,
        "url": f"https://www.themoviedb.org/movie/{item.get('id', '')}",
        "source": "TMDB",
    }


@lru_cache(maxsize=64)
def _fetch_itunes(
    query: str, media: str, entity: str, limit: int, country: str, lang: str
) -> tuple[dict[str, Any], ...]:
    response = requests.get(
        "https://itunes.apple.com/search",
        params={
            "term": query,
            "media": media,
            "entity": entity,
            "limit": limit,
            "country": country,
            "lang": lang,
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return tuple(response.json().get("results", []))


@lru_cache(maxsize=32)
def _fetch_gdelt(query: str, limit: int) -> tuple[dict[str, Any], ...]:
    response = requests.get(
        "https://api.gdeltproject.org/api/v2/doc/doc",
        params={"query": query, "mode": "ArtList", "maxrecords": limit, "format": "json"},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    return tuple(payload.get("articles", []))


@lru_cache(maxsize=32)
def _fetch_archive(query: str, limit: int) -> tuple[dict[str, Any], ...]:
    response = requests.get(
        "https://archive.org/advancedsearch.php",
        params={
            "q": f"{query} AND mediatype:(movies OR movingimage)",
            "fl[]": ["identifier", "title", "description", "subject", "mediatype"],
            "rows": limit,
            "page": 1,
            "output": "json",
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    return tuple(payload.get("response", {}).get("docs", []))


@lru_cache(maxsize=64)
def _fetch_google_news(query: str, limit: int, hl: str, ceid: str) -> tuple[dict[str, str], ...]:
    response = requests.get(
        "https://news.google.com/rss/search",
        params={"q": query, "hl": hl, "gl": ceid.split(":")[0], "ceid": ceid},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    root = ElementTree.fromstring(response.content)
    items: list[dict[str, str]] = []
    for item in root.findall("./channel/item")[:limit]:
        source = item.findtext("source") or "Google News"
        items.append(
            {
                "title": item.findtext("title") or "",
                "link": item.findtext("link") or "",
                "source": source,
                "language": hl.split("-")[0],
            }
        )
    return tuple(items)


@lru_cache(maxsize=64)
def _fetch_newsapi(query: str, limit: int, language_code: str) -> tuple[dict[str, Any], ...]:
    api_key = os.getenv("NEWSAPI_KEY", "")
    if not api_key:
        return tuple()

    response = requests.get(
        "https://newsapi.org/v2/everything",
        params={
            "q": query,
            "pageSize": limit,
            "sortBy": "publishedAt",
            "language": language_code,
            "apiKey": api_key,
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return tuple(response.json().get("articles", []))


@lru_cache(maxsize=64)
def _fetch_tmdb(query: str, limit: int, language_code: str) -> tuple[dict[str, Any], ...]:
    api_key = os.getenv("TMDB_API_KEY", "")
    if not api_key:
        return tuple()

    response = requests.get(
        "https://api.themoviedb.org/3/search/movie",
        params={
            "api_key": api_key,
            "query": query,
            "include_adult": "false",
            "page": 1,
            "language": language_code,
        },
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return tuple(response.json().get("results", [])[:limit])


def load_catalog(profile: UserProfile | None = None) -> list[dict[str, Any]]:
    if profile is None:
        return load_local_catalog()

    query_terms = _query_terms(profile)
    language_name = profile.preferred_language.strip().title() or "English"
    language = _language_config(language_name)
    language_seeds = _language_seed_terms(profile)
    live_items: list[dict[str, Any]] = []

    def add_items(items: list[dict[str, Any]]) -> None:
        seen_ids = {item["id"] for item in live_items}
        for item in items:
            if item["id"] not in seen_ids:
                live_items.append(item)
                seen_ids.add(item["id"])

    non_english_profile = language_name != "English"
    news_term = language_seeds["news"] if non_english_profile else next(
        (term for term in query_terms if term not in {"music", "movie", "podcast", "video"}),
        language_seeds["news"],
    )
    movie_term = language_seeds["movie"] if non_english_profile else next(
        (term for term in query_terms if term in {"film", "cinema", "movie", "drama", "romance", "science"}),
        language_seeds["movie"],
    )

    try:
        podcast_term = language_seeds["podcast"] if non_english_profile else next(
            (term for term in query_terms if term not in {"movie", "music", "video", "news"}),
            language_seeds["podcast"],
        )
        add_items([
            _normalize_itunes_item(item, "Podcast", language_name)
            for item in _fetch_itunes(
                podcast_term,
                "podcast",
                "podcast",
                FETCH_BATCH_SIZE,
                language["country"],
                language["itunes_lang"],
            )
        ])
        add_items([
            _normalize_itunes_item(item, "Music", language_name)
            for item in _fetch_itunes(
                language_seeds["music"],
                "music",
                "song",
                FETCH_BATCH_SIZE,
                language["country"],
                language["itunes_lang"],
            )
        ])
    except requests.RequestException:
        pass

    try:
        archive_term = next((term for term in query_terms if term in {"technology", "science", "education", "film", "entertainment"}), query_terms[0])
        add_items([_normalize_archive_item(item) for item in _fetch_archive(archive_term, FETCH_BATCH_SIZE)])
    except requests.RequestException:
        pass

    try:
        add_items([_normalize_tmdb_item(item) for item in _fetch_tmdb(movie_term, FETCH_BATCH_SIZE, language["code"])])
    except requests.RequestException:
        pass

    try:
        add_items([_normalize_newsapi_item(item) for item in _fetch_newsapi(news_term, FETCH_BATCH_SIZE, language["code"])])
    except requests.RequestException:
        pass

    try:
        add_items([
            _normalize_google_news_item(item)
            for item in _fetch_google_news(news_term, FETCH_BATCH_SIZE, language["rss_hl"], language["rss_ceid"])
        ])
    except (requests.RequestException, ElementTree.ParseError):
        try:
            add_items([_normalize_gdelt_item(item) for item in _fetch_gdelt(news_term, FETCH_BATCH_SIZE)])
        except (requests.RequestException, ValueError, KeyError, json.JSONDecodeError):
            pass

    if not any(item["domain"] == "Movie" for item in live_items):
        try:
            add_items([_normalize_archive_movie_item(item) for item in _fetch_archive(movie_term, FETCH_BATCH_SIZE)])
        except requests.RequestException:
            pass

    if not any(item["domain"] == "News" for item in live_items):
        try:
            add_items([
                _normalize_google_news_item(item)
                for item in _fetch_google_news(
                    language_seeds["news"],
                    FETCH_BATCH_SIZE,
                    language["rss_hl"],
                    language["rss_ceid"],
                )
            ])
        except (requests.RequestException, ElementTree.ParseError):
            pass

    if not any(item["domain"] == "Video" for item in live_items):
        try:
            add_items([_normalize_archive_item(item) for item in _fetch_archive("technology", FETCH_BATCH_SIZE)])
        except requests.RequestException:
            pass

    return live_items or load_local_catalog()


def _normalize(values: list[str]) -> list[str]:
    return [value.strip().lower() for value in values if value and value.strip()]


def _duration_bucket(minutes: int) -> str:
    if minutes <= 15:
        return "short"
    if minutes <= 45:
        return "medium"
    return "long"


def _duration_score(item_minutes: int, preferred_duration: str) -> float:
    current = _duration_bucket(item_minutes)
    if preferred_duration == "any":
        return 0.4
    if current == preferred_duration:
        return 1.0
    if {current, preferred_duration} in ({"short", "medium"}, {"medium", "long"}):
        return 0.5
    return 0.0


def _text_similarity(items: list[dict[str, Any]], profile: UserProfile) -> np.ndarray:
    query_text = " ".join(
        profile.favorite_genres
        + profile.favorite_moods
        + profile.favorite_domains
        + [profile.preferred_language, profile.query]
    ).strip()

    documents = [
        " ".join(
            [
                item["title"],
                item["domain"],
                item["genre"],
                item["mood"],
                item["language"],
                " ".join(item["tags"]),
                item["description"],
            ]
        )
        for item in items
    ]

    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(documents + [query_text or "personalized recommendations"])
    return cosine_similarity(matrix[:-1], matrix[-1]).flatten()


def build_user_profile(form_data: dict[str, Any]) -> UserProfile:
    return UserProfile(
        profile_name=str(form_data.get("profile_name", "Guest User")).strip() or "Guest User",
        age_group=str(form_data.get("age_group", "18-24")).strip(),
        occupation=str(form_data.get("occupation", "Student")).strip(),
        discovery_goal=str(form_data.get("discovery_goal", "Balanced exploration")).strip(),
        favorite_domains=_normalize(form_data.get("favorite_domains", [])),
        favorite_genres=_normalize(form_data.get("favorite_genres", [])),
        favorite_moods=_normalize(form_data.get("favorite_moods", [])),
        preferred_language=str(form_data.get("preferred_language", "English")).strip(),
        preferred_duration=str(form_data.get("preferred_duration", "any")).strip().lower(),
        query=str(form_data.get("query", "")).strip().lower(),
    )


def _apply_language_preference(items: list[dict[str, Any]], profile: UserProfile) -> tuple[list[dict[str, Any]], str | None]:
    preferred_language = profile.preferred_language.strip().lower()
    if not preferred_language or preferred_language == "any":
        return items, None

    matching_items = [item for item in items if item.get("language", "").strip().lower() == preferred_language]
    if matching_items:
        return matching_items, None

    close_matches = [
        item for item in items
        if preferred_language in item.get("title", "").lower() or preferred_language in item.get("description", "").lower()
    ]
    if close_matches:
        return close_matches, f"Showing best available matches related to {profile.preferred_language}."

    return items, f"Live providers returned limited {profile.preferred_language} results, so the feed was broadened."


def _apply_domain_preference(items: list[dict[str, Any]], profile: UserProfile) -> tuple[list[dict[str, Any]], str | None]:
    if not profile.favorite_domains:
        return items, None

    selected_domains = set(profile.favorite_domains)
    filtered = [item for item in items if item.get("domain", "").strip().lower() in selected_domains]
    if filtered:
        return filtered, None

    domain_labels = ", ".join(domain.title() for domain in profile.favorite_domains)
    return [], f"No live {domain_labels} recommendations were available for this profile."


def recommend_content(profile: UserProfile, limit: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    items = load_catalog(profile)
    items, domain_notice = _apply_domain_preference(items, profile)
    items, language_notice = _apply_language_preference(items, profile)
    similarity_scores = _text_similarity(items, profile)
    computed_limit = limit if limit is not None else max(INITIAL_FEED_SIZE, min(MAX_FEED_SIZE, len(profile.favorite_domains) * 6 or INITIAL_FEED_SIZE))

    scored_items: list[dict[str, Any]] = []
    raw_scores: list[float] = []
    for item, similarity in zip(items, similarity_scores):
        score = 0.0
        reasons: list[str] = []
        matched_signals = 0

        domain = item["domain"].lower()
        genre = item["genre"].lower()
        mood = item["mood"].lower()
        language = item["language"].lower()
        duration = _duration_bucket(item["duration_minutes"])

        if domain in profile.favorite_domains:
            score += 1.8
            reasons.append(f"matches your {domain} interest")
            matched_signals += 1
        elif profile.favorite_domains:
            score -= 0.2

        if genre in profile.favorite_genres:
            score += 2.2
            reasons.append(f"fits your {genre} preference")
            matched_signals += 1

        if mood in profile.favorite_moods:
            score += 1.6
            reasons.append(f"matches your {mood} mood")
            matched_signals += 1

        if profile.preferred_language and language == profile.preferred_language.lower():
            score += 2.0
            reasons.append(f"available in {item['language']}")
            matched_signals += 1
        elif profile.preferred_language and profile.preferred_language.lower() != "any":
            score -= 0.8

        duration_fit = _duration_score(item["duration_minutes"], profile.preferred_duration)
        score += duration_fit
        if duration_fit >= 1.0:
            reasons.append(f"{duration} format suits your time")
            matched_signals += 1

        score += float(similarity) * 3.2
        if similarity >= 0.15:
            reasons.append("strong semantic match to your interests")
            matched_signals += 1

        score += item["popularity"] / 100.0
        raw_scores.append(score)

        topic_tag = item["genre"]
        if profile.favorite_genres and genre in profile.favorite_genres:
            topic_tag = item["genre"]
        elif item.get("tags"):
            topic_tag = str(item["tags"][0]).title()

        why_pill = "↗ Broad cross-domain relevance detected"
        if len(profile.favorite_genres) >= 2 and genre in profile.favorite_genres:
            why_pill = f"↗ {item['genre']} + {profile.favorite_genres[0].title()} crossover match detected"
        elif domain in profile.favorite_domains and genre in profile.favorite_genres:
            why_pill = f"↗ {item['domain']} and {item['genre']} preference match detected"
        elif language == profile.preferred_language.lower():
            why_pill = f"↗ {item['language']} language preference match detected"
        elif similarity >= 0.15:
            why_pill = "↗ Semantic interest overlap detected"

        scored_items.append(
            {
                **item,
                "score": round(score, 3),
                "reasons": reasons[:3] or ["broadly aligned with your profile"],
                "matched_signals": matched_signals,
                "topic_tag": topic_tag,
                "why_pill": why_pill,
            }
        )

    if raw_scores:
        min_score = min(raw_scores)
        max_score = max(raw_scores)
    else:
        min_score = 0.0
        max_score = 1.0

    score_range = max(max_score - min_score, 0.001)
    for item in scored_items:
        normalized = (item["score"] - min_score) / score_range
        match_percentage = 62 + int(normalized * 33)
        if item["matched_signals"] >= 4:
            match_percentage = max(match_percentage, 90)
        item["match_percentage"] = min(match_percentage, 99)

    scored_items.sort(key=lambda item: item["score"], reverse=True)
    recommendations = scored_items[:computed_limit]
    metadata = {
        "language_notice": language_notice,
        "domain_notice": domain_notice,
        "active_sources": sorted({item.get("source", "Unknown") for item in recommendations}),
        "result_count": len(recommendations),
        "initial_visible_count": min(INITIAL_FEED_SIZE, len(recommendations)),
    }
    return recommendations, metadata


def get_filter_options() -> dict[str, list[str]]:
    items = load_local_catalog()
    return {
        "domains": sorted({item["domain"] for item in items}),
        "genres": sorted({item["genre"] for item in items}),
        "moods": sorted({item["mood"] for item in items}),
        "languages": list(SUPPORTED_LANGUAGES.keys()),
    }


def build_profile_summary(profile: UserProfile) -> list[str]:
    summary = [
        f"Profile: {profile.profile_name}",
        f"Audience: {profile.age_group} {profile.occupation}".strip(),
        f"Goal: {profile.discovery_goal}",
    ]

    if profile.favorite_domains:
        summary.append("Interested in " + ", ".join(profile.favorite_domains))
    if profile.favorite_genres:
        summary.append("Genres: " + ", ".join(profile.favorite_genres))
    if profile.favorite_moods:
        summary.append("Moods: " + ", ".join(profile.favorite_moods))

    domain_mix = [
        domain.title()
        for domain in profile.favorite_domains
    ]
    if domain_mix:
        summary.append("Formats: " + ", ".join(domain_mix))

    return summary
