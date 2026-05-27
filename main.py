"""
main.py — OmniMind Hub Routing & Orchestration Engine
FastAPI application: CORS, DB pool, and all API endpoints.
"""

import json
import logging
import os
import io
from contextlib import contextmanager
from typing import Any, Generator, List, Optional

import psycopg2
import psycopg2.extras
from psycopg2.pool import SimpleConnectionPool
# ⚠️ Added File and UploadFile modules here
from fastapi import FastAPI, HTTPException, Query, status, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

import pypdf
import docx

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
        "https://*.v0.dev",
        "https://omnimind-frontend-production.up.railway.app",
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
# Helpers: File Parsing & Tag Extraction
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


def _extract_text_from_bytes(file_bytes: bytes, filename: str) -> str:
    """Parses binary document bytes into clean text strings depending on extension."""
    ext = filename.split(".")[-1].lower()
    
    if ext == "txt":
        return file_bytes.decode("utf-8", errors="ignore")
        
    elif ext == "pdf":
        text = ""
        pdf_reader = pypdf.PdfReader(io.BytesIO(file_bytes))
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
        return text
        
    elif ext in ["docx", "doc"]:
        doc = docx.Document(io.BytesIO(file_bytes))
        return "\n".join([paragraph.text for paragraph in doc.paragraphs])
        
    else:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST, 
            detail=f"Unsupported format extensions for file: {filename}"
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post(
    "/api/materials",
    response_model=List[MaterialResponse],
    status_code=status.HTTP_201_CREATED,
    summary="Upload and auto-classify multiple knowledge documents simultaneously.",
)
async def create_materials(files: List[UploadFile] = File(...)) -> List[MaterialResponse]:
    """
    Automated Batch Upload Pipeline:
    1. Loop through all incoming multipart upload files.
    2. Extract raw text according to extension configuration (.pdf, .docx, .txt).
    3. Analyse content with AI services (category, tags, summary).
    4. Generate a 1536-dim vector semantic embedding block.
    5. Persist items sequentially to your Postgres instance.
    """
    logger.info("POST /api/materials — Processing batch upload of %d files", len(files))
    saved_records = []

    insert_sql = """
        INSERT INTO materials
            (title, content, category, tags, summary, embedding, is_user_contribution)
        VALUES
            (%s, %s, %s, %s::jsonb, %s, %s::vector, %s)
        RETURNING id, title, content, category, tags, summary, views, is_user_contribution;
    """

    for file_payload in files:
        filename = file_payload.filename or "Untitled Document"
        logger.info("Processing file in pipeline stream: %s", filename)

        try:
            # Step 1 — Extract document text content safely
            raw_bytes = await file_payload.read()
            extracted_text = _extract_text_from_bytes(raw_bytes, filename)

            if not extracted_text.strip():
                logger.warning("Skipping empty document resource: %s", filename)
                continue

            # Step 2 — Run through structural AI classification
            metadata = ai_service.analyze_content(filename, extracted_text)

            # Step 3 — Construct vector parameters
            combined_text = f"{filename}\n\n{extracted_text}"
            embedding: List[float] = ai_service.generate_embedding(combined_text)

            # Step 4 — Run persistent entry transaction loop
            with get_db_connection() as conn:
                with conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor) as cur:
                    cur.execute(
                        insert_sql,
                        (
                            filename,
                            extracted_text,
                            metadata.category,
                            json.dumps(metadata.tags),
                            metadata.summary,
                            embedding,
                            True,
                        ),
                    )
                    row = dict(cur.fetchone())
                    conn.commit()

            row["tags"] = _parse_tags(row.get("tags"))
            saved_records.append(MaterialResponse(**row))
            logger.info("Material chunk verified and saved: id=%s", row["id"])

        except psycopg2.Error as db_err:
            logger.error("Database connection failure context drop during %s process: %s", filename, db_err)
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Failed database transaction mapping record for item {filename}",
            ) from db_err
        except Exception as general_err:
            logger.error("Unexpected handler exception filtering item %s: %s", filename, general_err)
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Error parsing text context from item: {filename}. Ensure file integrity.",
            ) from general_err

    return saved_records


@app.get(
    "/api/materials/search",
    response_model=List[SearchResultItem],
    summary="Semantic similarity search across all knowledge documents.",
)
def search_materials(
    query: str = Query(..., min_length=1, description="Natural language search query."),
    limit: int = Query(default=5, ge=1, le=50, description="Maximum results to return."),
) -> List[SearchResultItem]:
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

    for dataset in (most_visited, recently_uploaded, user_contributions):
        for row in dataset:
            row["tags"] = _parse_tags(row.get("tags"))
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


@app.get("/health", include_in_schema=False)
def health_check() -> dict[str, str]:
    return {"status": "ok"}