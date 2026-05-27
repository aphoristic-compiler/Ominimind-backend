"""
main.py — OmniMind Hub Routing & Orchestration Engine
FastAPI application: CORS, DB pool, and all API endpoints.
"""

import json
import logging
import os
from contextlib import contextmanager
from typing import Any, Generator, List, Optional

import psycopg2
import psycopg2.extras
from psycopg2.pool import SimpleConnectionPool
from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import ai_service

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------
app = FastAPI(
    title="OmniMind Hub API",
    description="Knowledge Management and Semantic Search Platform",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS Middleware
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",
        "https://*.vercel.app",
        "https://*.v0.dev","https://omnimind-frontend-production.up.railway.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Database Connection Pool
# ---------------------------------------------------------------------------
_pool: SimpleConnectionPool | None = None


def _init_pool() -> None:
    """Initialise the psycopg2 connection pool from DATABASE_URL."""
    global _pool
    database_url = os.environ.get("DATABASE_URL")
    if not database_url:
        logger.error("DATABASE_URL environment variable is not set.")
        raise EnvironmentError("DATABASE_URL is required.")
    try:
        _pool = SimpleConnectionPool(minconn=1, maxconn=10, dsn=database_url)
        logger.info("Database connection pool initialised (min=1, max=10).")
    except psycopg2.OperationalError as exc:
        logger.error("Failed to initialise database connection pool: %s", exc)
        raise


@app.on_event("startup")
def on_startup() -> None:
    _init_pool()


@contextmanager
def get_db_connection() -> Generator[psycopg2.extensions.connection, None, None]:
    """
    Context manager that borrows a connection from the pool and guarantees
    it is returned—even on exception—to prevent pool exhaustion.
    """
    if _pool is None:
        raise RuntimeError("Database pool has not been initialised.")
    conn = _pool.getconn()
    try:
        yield conn
    except Exception:
        conn.rollback()
        raise
    finally:
        _pool.putconn(conn)


# ---------------------------------------------------------------------------
# Pydantic Request / Response Schemas
# ---------------------------------------------------------------------------
class MaterialCreateRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=500, description="Document title.")
    content: str = Field(..., min_length=1, description="Full document body.")


class MaterialResponse(BaseModel):
    id: int
    title: str
    content: str
    category: str
    tags: List[str]
    summary: str
    views: int
    is_user_contribution: bool


class SearchResultItem(BaseModel):
    id: int
    title: str
    content: str
    category: str
    tags: List[str]
    summary: str
    views: int


class DashboardStats(BaseModel):
    most_visited: List[dict[str, Any]]
    recently_uploaded: List[dict[str, Any]]
    user_contributions: List[dict[str, Any]]
    trending_topics: List[str]


# ---------------------------------------------------------------------------
# Helper: safely parse tags column (stored as JSON array in Postgres)
# ---------------------------------------------------------------------------
def _parse_tags(raw: Any) -> List[str]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return [raw]
    return []


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post(
    "/api/materials",
    response_model=MaterialResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and auto-classify a new knowledge document.",
)
def create_material(payload: MaterialCreateRequest) -> MaterialResponse:
    """
    Automated Upload Pipeline:
    1. Analyse content with AI (category, tags, summary).
    2. Generate a 1536-dim vector embedding.
    3. Persist all fields to PostgreSQL.
    4. Return the newly created record (embedding excluded).
    """
    logger.info("POST /api/materials — title='%s'", payload.title)

    # Step 1 — AI analysis (graceful degradation built into ai_service)
    metadata = ai_service.analyze_content(payload.title, payload.content)

    # Step 2 — Vector embedding
    combined_text = f"{payload.title}\n\n{payload.content}"
    embedding: List[float] = ai_service.generate_embedding(combined_text)

    # Step 3 — Persist
    insert_sql = """
        INSERT INTO materials
            (title, content, category, tags, summary, embedding, is_user_contribution)
        VALUES
            (%s, %s, %s, %s::jsonb, %s, %s::vector, %s)
        RETURNING id, title, content, category, tags, summary, views, is_user_contribution;
    """

    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(
                    insert_sql,
                    (
                        payload.title,
                        payload.content,
                        metadata.category,
                        json.dumps(metadata.tags),
                        metadata.summary,
                        embedding,  # psycopg2 will serialise as Postgres array literal
                        True,
                    ),
                )
                row = dict(cur.fetchone())
                conn.commit()
    except psycopg2.Error as exc:
        logger.error("Database error during material insert: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to persist material. Please try again.",
        ) from exc

    row["tags"] = _parse_tags(row.get("tags"))
    logger.info("Material created — id=%s, category='%s'", row["id"], row["category"])
    return MaterialResponse(**row)


@app.get(
    "/api/materials/search",
    response_model=List[SearchResultItem],
    summary="Semantic similarity search across all knowledge documents.",
)
def search_materials(
    query: str = Query(..., min_length=1, description="Natural language search query."),
    limit: int = Query(default=5, ge=1, le=50, description="Maximum results to return."),
) -> List[SearchResultItem]:
    """
    Semantic Search Engine:
    1. Embed the query string.
    2. Run a pgvector cosine-distance query against the materials table.
    3. Return the top `limit` matches ranked by similarity.
    """
    logger.info("GET /api/materials/search — query='%s', limit=%d", query, limit)

    if not query.strip():
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Query string must not be blank.",
        )

    query_vector: List[float] = ai_service.generate_embedding(query)

    search_sql = """
        SELECT id, title, content, category, tags, summary, views
        FROM materials
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """

    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(search_sql, (query_vector, limit))
                rows = [dict(r) for r in cur.fetchall()]
    except psycopg2.Error as exc:
        logger.error("Database error during semantic search: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Search query failed. Please try again.",
        ) from exc

    results = []
    for row in rows:
        row["tags"] = _parse_tags(row.get("tags"))
        results.append(SearchResultItem(**row))

    logger.info("Search returned %d results for query='%s'", len(results), query)
    return results


@app.get(
    "/api/dashboard/stats",
    response_model=DashboardStats,
    summary="Aggregated metrics for the OmniMind Hub dashboard.",
)
def get_dashboard_stats() -> DashboardStats:
    """
    Aggregated Metrics Engine — executes four targeted queries and returns a
    single unified payload ready to hydrate all dashboard visual components.
    """
    logger.info("GET /api/dashboard/stats")

    sql_most_visited = """
        SELECT id, title, category, tags, summary, views
        FROM materials
        ORDER BY views DESC
        LIMIT 3;
    """
    sql_recent = """
        SELECT id, title, category, tags, summary, created_at
        FROM materials
        ORDER BY created_at DESC
        LIMIT 4;
    """
    sql_contributions = """
        SELECT id, title, category, tags, summary, views, created_at
        FROM materials
        WHERE is_user_contribution = TRUE
        ORDER BY created_at DESC;
    """
    sql_tags = """
        SELECT DISTINCT jsonb_array_elements_text(tags) AS tag
        FROM materials
        LIMIT 30;
    """

    try:
        with get_db_connection() as conn:
            with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                cur.execute(sql_most_visited)
                most_visited = [dict(r) for r in cur.fetchall()]

                cur.execute(sql_recent)
                recently_uploaded = [dict(r) for r in cur.fetchall()]

                cur.execute(sql_contributions)
                user_contributions = [dict(r) for r in cur.fetchall()]

                cur.execute(sql_tags)
                trending_topics = [r["tag"] for r in cur.fetchall()]

    except psycopg2.Error as exc:
        logger.error("Database error fetching dashboard stats: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to load dashboard statistics.",
        ) from exc

    # Normalise tags in every result set
    for dataset in (most_visited, recently_uploaded, user_contributions):
        for row in dataset:
            row["tags"] = _parse_tags(row.get("tags"))
            # Serialise datetime objects for JSON compatibility
            if "created_at" in row and hasattr(row["created_at"], "isoformat"):
                row["created_at"] = row["created_at"].isoformat()

    logger.info(
        "Dashboard stats assembled — most_visited=%d, recent=%d, contributions=%d, topics=%d",
        len(most_visited),
        len(recently_uploaded),
        len(user_contributions),
        len(trending_topics),
    )

    return DashboardStats(
        most_visited=most_visited,
        recently_uploaded=recently_uploaded,
        user_contributions=user_contributions,
        trending_topics=trending_topics,
    )


# ---------------------------------------------------------------------------
# Health Check
# ---------------------------------------------------------------------------
@app.get("/health", include_in_schema=False)
def health_check() -> dict[str, str]:
    return {"status": "ok"}
