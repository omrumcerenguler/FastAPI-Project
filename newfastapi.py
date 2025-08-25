from __future__ import annotations

# === FastAPI app for unit-level (birim) yearly forecasts ===
# This service exposes endpoints to:
#  - list birimler (units)
#  - get historical yearly publication counts for a birim
#  - forecast future years for a birim using Prophet (if installed) or Linear Regression fallback
#
# It reuses the same MSSQL connection style you used in analiz.py via environment variables.
# Required env keys in a .env file (same as analiz.py):
#   DB_HOST, DB_NAME, DB_USER, DB_PASS, DB_DRIVER, DB_ENCRYPT, DB_TRUST
#
# Run locally:
#   uvicorn newfastapi:app --reload --port 8000
#
# Example calls:
#   GET  /birimler?q=fen – search birimler by name
#   GET  /history/birim?birim_id=123&year_min=2015
#   POST /forecast/birim {"birim_id": 123, "years_ahead": 3, "model": "prophet"}

import os
import datetime
import logging
import re
import zlib
import time
from typing import List, Optional, Literal, Dict, Any
from typing import cast, Mapping, TypedDict
from functools import lru_cache

import pandas as pd
import numpy as np
from fastapi import FastAPI, Query, HTTPException, Response
from fastapi.responses import RedirectResponse
from fastapi.responses import HTMLResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.openapi.docs import get_swagger_ui_html
from pydantic import BaseModel, Field
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from dotenv import load_dotenv
from urllib.parse import quote_plus

# --- lightweight TTL cache for /birimler results ---
_BIRIMLER_CACHE: Dict[str, Any] = {}
_BIRIMLER_TTL_SEC = 120  # 2 minutes

def _cache_key_birimler(q: Optional[str], years: Optional[int], limit: int) -> str:
    return f"q={str(q or '').strip().lower()}|years={str(years)}|limit={int(limit)}"

def _cache_get_birimler(key: str) -> Optional[pd.DataFrame]:
    rec = _BIRIMLER_CACHE.get(key)
    if not rec:
        return None
    ts = rec.get("ts", 0)
    if time.time() - ts > _BIRIMLER_TTL_SEC:
        _BIRIMLER_CACHE.pop(key, None)
        return None
    try:
        return pd.read_json(rec["json"], orient="split")
    except Exception:
        return None

def _cache_set_birimler(key: str, df: pd.DataFrame) -> None:
    try:
        _BIRIMLER_CACHE[key] = {"ts": time.time(), "json": df.to_json(orient="split")}
    except Exception:
        pass

# --- Optional ML imports ---
try:  # Prophet is preferred if available
    from prophet import Prophet  # type: ignore
    HAS_PROPHET = True
except Exception:  # pragma: no cover
    HAS_PROPHET = False

try:
    from sklearn.linear_model import LinearRegression  # type: ignore
    HAS_SKLEARN = True
except Exception:  # pragma: no cover
    HAS_SKLEARN = False

# Reduce noisy logs from prophet/cmdstan if present
for _name in ("cmdstanpy", "prophet", "stanio"):
    logging.getLogger(_name).setLevel(logging.CRITICAL)

load_dotenv()  # load .env if present

# === Database engine ===
DB_HOST = os.getenv("DB_HOST", "localhost")
DB_NAME = os.getenv("DB_NAME", "master")
DB_USER = os.getenv("DB_USER", "sa")
DB_PASS = os.getenv("DB_PASS", "")
DB_DRIVER = os.getenv("DB_DRIVER", "ODBC Driver 17 for SQL Server")
DB_ENCRYPT = os.getenv("DB_ENCRYPT", "no")  # yes/no
DB_TRUST = os.getenv("DB_TRUST", "yes")    # yes/no

user_q = quote_plus(DB_USER)
pass_q = quote_plus(DB_PASS)
driver_q = quote_plus(DB_DRIVER)

CONNECTION_STRING = (
    f"mssql+pyodbc://{user_q}:{pass_q}@{DB_HOST}/{DB_NAME}"
    f"?driver={driver_q}&Encrypt={DB_ENCRYPT}&TrustServerCertificate={DB_TRUST}"
)

engine: Engine = create_engine(
    CONNECTION_STRING,
    pool_pre_ping=True,
    pool_recycle=1800,
    fast_executemany=True,
)


app = FastAPI(
    title="CU Birim & Alan Tahmin Servisi",
    version="1.0.0",
    description=(
        "Birim (YÖKSİS) ve araştırma alanı bazında geçmiş/yıllık yayın sayıları ile \n"
        "Prophet ve Linear modelleri kullanarak ileriye dönük tahminler üreten servis.\n\n"
        "Temel uçlar:\n"
        "- /birimler: İsimle arama\n"
        "- /history/birim: Birim geçmişi (tek/çoklu)\n"
        "- /history/alan: Alan geçmişi\n"
        "- /history/birim-alan: Birim∩Alan geçmişi\n"
        "- /alanlar: Alan arama (distinct liste)\n"
        "- /forecast/birim: Birim tahmini (tek/çoklu)\n"
        "- /forecast/alan: Alan tahmini (Prophet+Linear)\n"
        "- /forecast/birim-alan: Birim∩Alan tahmini (Prophet+Linear)\n"
    ),
    docs_url=None,
    redoc_url=None,
)

# --- CORS middleware (configurable via env CORS_ORIGINS) ---
_cors_env = os.getenv("CORS_ORIGINS", "*")
_cors_list = [o.strip() for o in _cors_env.split(",") if o.strip()] or ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Static files & browser icon routes ---
# Serve /static if a local "static" folder exists next to this file
STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    path = os.path.join(STATIC_DIR, "favicon.ico")
    if os.path.exists(path):
        return FileResponse(path)
    return Response(status_code=404)

@app.get("/apple-touch-icon.png", include_in_schema=False)
def apple_icon():
    path = os.path.join(STATIC_DIR, "apple-touch-icon.png")
    if os.path.exists(path):
        return FileResponse(path)
    return Response(status_code=404)

@app.get("/apple-touch-icon-precomposed.png", include_in_schema=False)
def apple_icon_pre():
    path = os.path.join(STATIC_DIR, "apple-touch-icon.png")
    if os.path.exists(path):
        return FileResponse(path)
    return Response(status_code=404)

# Root route redirect to docs
@app.get("/", include_in_schema=False)
def root_to_docs():
    return RedirectResponse(url="/docs")

# --- Custom Swagger UI with Clear-fix JS ---
@app.get("/docs", include_in_schema=False)
def custom_swagger_ui() -> HTMLResponse:
    html = get_swagger_ui_html(
        openapi_url=app.openapi_url or "/openapi.json",
        title=app.title,
        swagger_ui_parameters={
            "persistAuthorization": False,
            "displayRequestDuration": True,
            "tryItOutEnabled": True,
        },
    )
    # Inject a tiny script that hard-clears inputs when "Clear" is clicked
    extra_js = r"""
    <script>
    (function () {
      function hardClear(container) {
        try {
          if (!container) return;
          const scope = container.closest('.opblock') || document;
          const inputs = scope.querySelectorAll('input[type="text"], input[type="number"], input[type="search"], textarea');
          inputs.forEach(function(el){
            el.value = '';
            el.dispatchEvent(new Event('input', { bubbles: true }));
            el.dispatchEvent(new Event('change', { bubbles: true }));
          });
          const checks = scope.querySelectorAll('input[type="checkbox"]');
          checks.forEach(function(el){
            el.checked = false;
            el.dispatchEvent(new Event('change', { bubbles: true }));
          });
          const selects = scope.querySelectorAll('select');
          selects.forEach(function(el){
            el.selectedIndex = 0;
            el.dispatchEvent(new Event('change', { bubbles: true }));
          });
        } catch(e) { console.warn('hardClear failed', e); }
      }
      // Delegate clicks; handle any button that *looks* like a Clear in Swagger UI
      document.addEventListener('click', function(ev){
        const btn = ev.target.closest('button');
        if (!btn) return;
        const text = (btn.textContent || '').trim().toLowerCase();
        if (text === 'clear' || text === 'temizle') {
          // Let Swagger do its default clear first, then hard-clear our way
          setTimeout(function(){ hardClear(btn); }, 30);
        }
      }, true);
    })();
    </script>
    """
    body = html.body.decode("utf-8") if isinstance(html.body, (bytes, bytearray)) else str(html.body)
    return HTMLResponse(body.replace("</body>", extra_js + "</body>"))

# === Pydantic models ===
class ForecastRequest(BaseModel):
    birim_id: Optional[int] = Field(None, description="YOKSIS birim ID si. Birim adı verilmiyorsa zorunlu.")
    birim_ids: Optional[List[int]] = Field(None, description="Birden fazla YOKSIS birim ID (ör: [107211, 107463])")
    birim_adi: Optional[str] = Field(None, description="Birim adı (tam veya kısmi).")
    year_min: Optional[int] = Field(None, description="Minimum yıl (tarihsel veri için filtre)")
    year_max: Optional[int] = Field(None, description="Maksimum yıl (tarihsel veri için filtre)")
    years_ahead: Optional[int] = Field(None, ge=1, le=10, description="Kaç yıl ileriye tahmin (opsiyonel). target_year yoksa zorunlu")
    target_year: Optional[int] = Field(None, description="Belirli bir yıl için tahmin istenirse (years_ahead yerine)")
    model: Literal["auto", "prophet", "linear"] = Field("auto", description="Tahmin modeli: Prophet varsa auto onu kullanır, yoksa linear")

class ForecastPoint(BaseModel):
    yil: int
    deger: float


class ForecastResponse(BaseModel):
    birim: str
    model: str
    history: List[ForecastPoint]
    forecast: List[ForecastPoint]

# --- New: HistorySeries model for separate birim history output
class HistorySeries(BaseModel):
    birim_id: int
    birim_adi: Optional[str] = None
    series: List[ForecastPoint]

# --- New: Return both models' full forecasts
class ForecastBothResponse(BaseModel):
    birim: str
    # Prophet section (optional if Prophet yok)
    prophet_model: Optional[str] = None
    prophet_forecast: Optional[List[ForecastPoint]] = None
    prophet_note: Optional[str] = None
    # Linear section (her zaman)
    linear_model: str
    linear_forecast: List[ForecastPoint]

# --- New: Single-year forecast value response model
class ForecastValueResponse(BaseModel):
    birim: str
    model: str
    target_year: int
    value: float

    
class ForecastOutput(TypedDict):
    model: str
    history_df: pd.DataFrame
    forecast_df: pd.DataFrame    

# === Multi-birim forecast models ===
class ForecastMultiRequest(BaseModel):
    birim_ids: List[int] = Field(..., description="Birden fazla YOKSIS birim ID")
    year_min: Optional[int] = Field(None, description="Minimum yıl (tarihsel veri için filtre)")
    year_max: Optional[int] = Field(None, description="Maksimum yıl (tarihsel veri için filtre)")
    years_ahead: Optional[int] = Field(None, ge=1, le=10, description="Kaç yıl ileriye tahmin (opsiyonel). target_year yoksa zorunlu")
    target_year: Optional[int] = Field(None, description="Belirli bir yıl için tahmin istenirse (years_ahead yerine)")

class ForecastPerBirim(BaseModel):
    birim_id: int
    birim_adi: Optional[str] = None
    prophet_model: Optional[str] = None
    prophet_forecast: Optional[List[ForecastPoint]] = None
    prophet_note: Optional[str] = None
    linear_model: Optional[str] = None
    linear_forecast: Optional[List[ForecastPoint]] = None
    note: Optional[str] = None  # genel not (ör. veri yok)

class ForecastMultiResponse(BaseModel):
    forecasts: List[ForecastPerBirim]

# === Field-based forecast models ===
class FieldForecastResponse(BaseModel):
    alan: str
    prophet_model: Optional[str] = None
    prophet_forecast: Optional[List[ForecastPoint]] = None
    prophet_note: Optional[str] = None
    linear_model: str
    linear_forecast: List[ForecastPoint]

class BirimAlanForecastResponse(BaseModel):
    birim: str
    alan: str
    prophet_model: Optional[str] = None
    prophet_forecast: Optional[List[ForecastPoint]] = None
    prophet_note: Optional[str] = None
    linear_model: str
    linear_forecast: List[ForecastPoint]

# === Alan distinct search models ===
class AlanItem(BaseModel):
    alan: str
    count: int
    source_columns: List[str] = Field(default_factory=list)
    id: Optional[int] = None

class AlanListResponse(BaseModel):
    items: List[AlanItem]
# === SQL helpers ===

# === SQL helpers ===
# NOTE: Joins per your schema:
#   dbo.WOSHit (HitId, SourcePublishYear)
#     -> dbo.WosAddress (HitId, AddressId)
#     -> dbo.WosAdressOrg (AddressId, OrgId)
#     -> dbo.YoksisBirim (YoksisId, Ad)
# We assume WosAdressOrg.OrgId == YoksisBirim.YoksisId.

SQL_LIST_BIRIMLER = text(
    """
    SELECT TOP 50 
        yb.YoksisId AS BirimID,
        yb.Ad       AS BirimAdi
    FROM dbo.YoksisBirim yb
    WHERE (
        :q IS NULL 
        OR LOWER(yb.Ad)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:q) COLLATE Turkish_CI_AI + '%'
        OR LOWER(yb.AdIng) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:q) COLLATE Turkish_CI_AI + '%'
    )
    ORDER BY yb.Ad
    """
)

# --- Fallback: simple birimler list without joins/counts ---
SQL_LIST_BIRIMLER_FALLBACK = text(
    """
    SELECT TOP 50 
        yb.YoksisId AS BirimID,
        yb.Ad       AS BirimAdi
    FROM dbo.YoksisBirim yb
    WHERE (
        :q IS NULL 
        OR LOWER(yb.Ad)    LIKE '%' + LOWER(:q) + '%'
        OR (TRY_CAST(yb.AdIng AS NVARCHAR(4000)) IS NOT NULL AND LOWER(TRY_CAST(yb.AdIng AS NVARCHAR(4000))) LIKE '%' + LOWER(:q) + '%')
    )
    ORDER BY yb.Ad
    """
)


SQL_GET_BIRIM_BY_ID = text(
    """
    SELECT TOP 1 yb.YoksisId, yb.Ad, yb.AdIng
    FROM dbo.YoksisBirim yb
    WHERE yb.YoksisId = :id
    """
)

# --- Ancestor chain for university fallback ---
SQL_GET_ANCESTORS = text(
    """
    WITH cte AS (
        SELECT yb.YoksisId, yb.Ad, yb.AdIng, yb.UstYoksisId
        FROM dbo.YoksisBirim yb
        WHERE yb.YoksisId = :id
        UNION ALL
        SELECT p.YoksisId, p.Ad, p.AdIng, p.UstYoksisId
        FROM dbo.YoksisBirim p
        JOIN cte ON p.YoksisId = cte.UstYoksisId
    )
    SELECT * FROM cte
    """
)


SQL_HISTORY_BY_BIRIM = text(
    """
    SELECT 
        wh.SourcePublishYear AS Yil,
        COUNT(*) AS YayinSayisi
    FROM dbo.WOSHit wh
    JOIN dbo.WosAddress wa     ON wa.HitId = wh.HitId
    JOIN dbo.WosAdressOrg org  ON org.AddressId = wa.AddressId
    WHERE
        (
            (:ad IS NOT NULL AND (
                LOWER(org.Contenta) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:ad)    COLLATE Turkish_CI_AI + '%'
                OR LOWER(:ad)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(org.Contenta) COLLATE Turkish_CI_AI + '%'
            ))
            OR
            (:ading IS NOT NULL AND (
                LOWER(org.Contenta) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:ading) COLLATE Turkish_CI_AI + '%'
                OR LOWER(:ading) COLLATE Turkish_CI_AI LIKE '%' + LOWER(org.Contenta) COLLATE Turkish_CI_AI + '%'
            ))
        )
        AND (:ymin IS NULL OR wh.SourcePublishYear >= :ymin)
        AND (:ymax IS NULL OR wh.SourcePublishYear <= :ymax)
    GROUP BY wh.SourcePublishYear
    ORDER BY wh.SourcePublishYear
    """
)

# --- Fallback: keyword-based history SQL ---
SQL_HISTORY_BY_KEYWORDS = text(
    """
    SELECT 
        wh.SourcePublishYear AS Yil,
        COUNT(*) AS YayinSayisi
    FROM dbo.WOSHit wh
    JOIN dbo.WosAddress wa     ON wa.HitId = wh.HitId
    JOIN dbo.WosAdressOrg org  ON org.AddressId = wa.AddressId
    WHERE
        (
            :uni IS NULL
            OR LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni)      COLLATE Turkish_CI_AI + '%'
            OR LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni_base) COLLATE Turkish_CI_AI + '%'
            OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni)      COLLATE Turkish_CI_AI + '%'
            OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni_base) COLLATE Turkish_CI_AI + '%'
            OR LOWER(wa.city)         COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni_base) COLLATE Turkish_CI_AI + '%'
        )
        AND (
            :kw1 IS NULL AND :kw2 IS NULL AND :kw3 IS NULL
            OR ( :kw1 IS NOT NULL AND (
                    LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw1) COLLATE Turkish_CI_AI + '%'
                 OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw1) COLLATE Turkish_CI_AI + '%'
            ))
            OR ( :kw2 IS NOT NULL AND (
                    LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw2) COLLATE Turkish_CI_AI + '%'
                 OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw2) COLLATE Turkish_CI_AI + '%'
            ))
            OR ( :kw3 IS NOT NULL AND (
                    LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw3) COLLATE Turkish_CI_AI + '%'
                 OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw3) COLLATE Turkish_CI_AI + '%'
            ))
        )
        AND (:ymin IS NULL OR wh.SourcePublishYear >= :ymin)
        AND (:ymax IS NULL OR wh.SourcePublishYear <= :ymax)
    GROUP BY wh.SourcePublishYear
    ORDER BY wh.SourcePublishYear
    """
)

SQL_MATCH_ORG_SAMPLE = text(
    """
    SELECT DISTINCT TOP 50 org.Contenta
    FROM dbo.WosAdressOrg org
    WHERE (
        (:ad IS NOT NULL AND (
            LOWER(org.Contenta) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:ad) COLLATE Turkish_CI_AI + '%'
            OR LOWER(:ad) COLLATE Turkish_CI_AI LIKE '%' + LOWER(org.Contenta) COLLATE Turkish_CI_AI + '%'
        ))
        OR
        (:ading IS NOT NULL AND (
            LOWER(org.Contenta) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:ading) COLLATE Turkish_CI_AI + '%'
            OR LOWER(:ading) COLLATE Turkish_CI_AI LIKE '%' + LOWER(org.Contenta) COLLATE Turkish_CI_AI + '%'
        ))
    )
    ORDER BY org.Contenta
    """
)

SQL_MATCH_YEAR_COUNTS = text(
    """
    SELECT wh.SourcePublishYear AS Yil, COUNT(*) AS Cnt
    FROM dbo.WOSHit wh
    JOIN dbo.WosAddress wa    ON wa.HitId = wh.HitId
    JOIN dbo.WosAdressOrg org ON org.AddressId = wa.AddressId
    WHERE (
        (:ad IS NOT NULL AND (
            LOWER(org.Contenta) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:ad) COLLATE Turkish_CI_AI + '%'
            OR LOWER(:ad) COLLATE Turkish_CI_AI LIKE '%' + LOWER(org.Contenta) COLLATE Turkish_CI_AI + '%'
        ))
        OR
        (:ading IS NOT NULL AND (
            LOWER(org.Contenta) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:ading) COLLATE Turkish_CI_AI + '%'
            OR LOWER(:ading) COLLATE Turkish_CI_AI LIKE '%' + LOWER(org.Contenta) COLLATE Turkish_CI_AI + '%'
        ))
    )
    GROUP BY wh.SourcePublishYear
    ORDER BY wh.SourcePublishYear
    """
)

# --- SQL: org.Contenta sample by keyword fallback logic ---
SQL_MATCH_ORG_SAMPLE_KW = text(
    """
    SELECT DISTINCT TOP 50 org.Contenta, wa.full_address, wa.city, wa.country
    FROM dbo.WosAdressOrg org
    JOIN dbo.WosAddress wa ON wa.AddressId = org.AddressId
    WHERE (
        :uni IS NULL
        OR LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni)      COLLATE Turkish_CI_AI + '%'
        OR LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni_base) COLLATE Turkish_CI_AI + '%'
        OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni)      COLLATE Turkish_CI_AI + '%'
        OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni_base) COLLATE Turkish_CI_AI + '%'
        OR LOWER(wa.city)         COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni_base) COLLATE Turkish_CI_AI + '%'
    )
    AND (
        :kw1 IS NULL AND :kw2 IS NULL AND :kw3 IS NULL
        OR ( :kw1 IS NOT NULL AND (
                LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw1) COLLATE Turkish_CI_AI + '%'
             OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw1) COLLATE Turkish_CI_AI + '%'
        ))
        OR ( :kw2 IS NOT NULL AND (
                LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw2) COLLATE Turkish_CI_AI + '%'
             OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw2) COLLATE Turkish_CI_AI + '%'
        ))
        OR ( :kw3 IS NOT NULL AND (
                LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw3) COLLATE Turkish_CI_AI + '%'
             OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw3) COLLATE Turkish_CI_AI + '%'
        ))
    )
    ORDER BY org.Contenta
    """
)

# --- SQL: sample org.Contenta/full_address/city/country for debugging ---
# --- SQL: sample org.Contenta/full_address/city/country for debugging ---
SQL_SAMPLE_ORG = text(
    """
    SELECT DISTINCT TOP 50 org.Contenta, wa.full_address, wa.city, wa.country
    FROM dbo.WosAdressOrg org
    JOIN dbo.WosAddress wa ON wa.AddressId = org.AddressId
    WHERE (:q IS NULL
           OR LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:q) COLLATE Turkish_CI_AI + '%'
           OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:q) COLLATE Turkish_CI_AI + '%')
    ORDER BY org.Contenta
    """
)

# --- Discover text columns on WOSHit to match research fields (robust to schema diffs) ---
@lru_cache(maxsize=1)
def get_hit_text_columns() -> List[str]:
    """Return available text columns on dbo.WOSHit that can contain field/area keywords.
    We query all column names once and intersect with a safe candidate list. This avoids
    problematic `IN :names` bindings on some ODBC drivers.
    """
    candidates = [
        "ResearchAreas", "ResearchAreasPrimary", "ResearchFields", "Fields",
        "WOSCategory", "WOSCategories", "SC", "Subjects", "Subject", "Category",
        "Title", "Abstract", "Keywords", "AuthorKeywords",
        "KeywordsAuthorKeywords", "KeywordsPlus", "AbstractText",
    ]
    with engine.begin() as conn:
        rows = pd.read_sql(
            text("SELECT name FROM sys.columns WHERE object_id = OBJECT_ID('dbo.WOSHit')"),
            conn,
        )
    if rows.empty:
        return []

    # Build a case-insensitive map of existing column names → their exact form
    existing = [str(n) for n in rows["name"].tolist()]
    existing_lower = {n.lower(): n for n in existing}

    cols: List[str] = []
    for cand in candidates:
        key = cand.lower()
        if key in existing_lower:
            cols.append(existing_lower[key])  # keep exact name from DB
    return cols

# --- Helper: deterministic numeric id for field tokens ---
def _numeric_id_for_token(token: str) -> int:
    """
    Return a deterministic non-negative 32‑bit integer id from a field token.
    Uses CRC32 over a lowercased, Turkish‑folded version of the token.
    """
    base = (fold_tr(token) or token).lower().encode("utf-8", errors="ignore")
    return zlib.crc32(base) & 0xFFFFFFFF

# --- Helper: deterministic id/slug for field tokens (string slug, legacy) ---
def _slugify_token_for_id(token: str) -> str:
    """
    Create a stable id from a field token. Lowercase, fold Turkish letters, keep
    alphanumerics, collapse others to '-'.
    """
    t = fold_tr(token) or token
    t = t.lower()
    t = re.sub(r"[^a-z0-9]+", "-", t).strip("-")
    return t or "field"

# --- Helper: search distinct alan/field tokens across all columns ---
def search_distinct_fields(q: str, limit: int = 50) -> List[Dict[str, Any]]:
    """
    Search distinct field/alan tokens across all field columns in dbo.WOSHit.
    Returns list of dicts: {"alan": token, "count": n, "source_columns": [...], "id": ...}
    """
    import collections
    import re as _re
    q = (q or "").strip()
    if not q:
        return []
    cols = get_hit_text_columns()
    if not cols:
        return []
    # Build dynamic SQL: select top 2000 all candidate columns
    select_cols = ", ".join([f"wh.[{c}]" for c in cols])
    sql = f"SELECT TOP 2000 {select_cols} FROM dbo.WOSHit wh WHERE (" + " OR ".join(
        [f"LOWER(ISNULL(wh.[{c}], '')) LIKE '%' + LOWER(:q) + '%'" for c in cols]
    ) + ")"
    # Query and process
    with engine.begin() as conn:
        result = conn.execute(text(sql), {"q": q}).fetchall()
    # Each row: tuple of values for the candidate columns
    freq: collections.Counter = collections.Counter()
    sources: Dict[str, set] = {}
    last_seen: Dict[str, str] = {}
    q_lc = q.lower()
    for row in result:
        for idx, val in enumerate(row):
            if not val or not isinstance(val, str):
                continue
            colname = cols[idx]
            # Split on ; | , (regex)
            tokens = _re.split(r"[;|,]+", val)
            for t in tokens:
                t1 = t.strip().strip('"').strip("'")
                if len(t1) < 2:
                    continue
                token_lc = t1.lower()
                if q_lc not in token_lc:
                    continue
                freq[token_lc] += 1
                last_seen[token_lc] = t1  # store original-case last seen
                sources.setdefault(token_lc, set()).add(colname)
    # Prepare output
    items = []
    for token_lc, count in freq.items():
        original = last_seen[token_lc]
        items.append({
            "alan": original,
            "count": count,
            "source_columns": sorted(list(sources.get(token_lc, []))),
            "id": _numeric_id_for_token(original),
        })
    # Sort by count desc, then token asc
    items.sort(key=lambda x: (-x["count"], x["alan"].lower()))
    return items[:limit]


# --- Helper: resolve keyword by synthetic id ---
def resolve_kw_by_synthetic_id(sid: int, sample_limit: int = 5000) -> Optional[str]:
    """
    Try to resolve a field keyword from a synthetic id produced by _numeric_id_for_token.
    We scan a sample of WOSHit text columns, tokenize, and return the first token whose
    crc32-based id matches `sid`.
    """
    try:
        cols = get_hit_text_columns()
        if not cols:
            return None
        select_cols = ", ".join([f"wh.[{c}]" for c in cols])
        sql = f"SELECT TOP {sample_limit} {select_cols} FROM dbo.WOSHit wh"
        with engine.begin() as conn:
            rows = conn.execute(text(sql)).fetchall()
        import re as _re
        for row in rows:
            for _, val in enumerate(row):
                if not val or not isinstance(val, str):
                    continue
                tokens = _re.split(r"[;|,]+", val)
                for t in tokens:
                    t1 = t.strip().strip('"').strip("'")
                    if len(t1) < 2:
                        continue
                    if _numeric_id_for_token(t1) == int(sid):
                        return t1
    except Exception:
        return None
    return None

# === Data access ===

def list_birimler(q: Optional[str]) -> pd.DataFrame:
    params_q: Dict[str, Any] = {"q": q}
    with engine.begin() as conn:
        try:
            df = pd.read_sql(SQL_LIST_BIRIMLER, conn, params=cast(Mapping[str, Any], params_q))
        except Exception:
            df = pd.read_sql(SQL_LIST_BIRIMLER_FALLBACK, conn, params=cast(Mapping[str, Any], params_q))
    return df


# --- New: Helper to list birimler alphabetically without counts ---
def list_birimler_with_counts(q: Optional[str], limit: int = 20) -> pd.DataFrame:
    """Return birimler alphabetically; counts removed for speed."""
    df = list_birimler(q)
    if df.empty:
        return df
    cols = {c.lower(): c for c in df.columns}
    name_col = cols.get("birimadi", "BirimAdi")
    df = df.sort_values([name_col]).head(limit).reset_index(drop=True)
    return df


def get_birim_names_by_id(birim_id: int) -> Dict[str, Optional[str]]:
    params_id: Dict[str, Any] = {"id": birim_id}
    with engine.begin() as conn:
        row = pd.read_sql(SQL_GET_BIRIM_BY_ID, conn, params=cast(Mapping[str, Any], params_id))
    if row.empty:
        return {"Ad": None, "AdIng": None}
    rec = row.iloc[0]
    return {"Ad": rec.get("Ad"), "AdIng": rec.get("AdIng")}



# --- Text helpers ---
TR_FOLD_MAP = str.maketrans({
    "ç": "c", "Ç": "c",
    "ğ": "g", "Ğ": "g",
    "ı": "i", "İ": "i",
    "ö": "o", "Ö": "o",
    "ş": "s", "Ş": "s",
    "ü": "u", "Ü": "u",
})

def fold_tr(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    try:
        return s.translate(TR_FOLD_MAP)
    except Exception:
        return s

# --- Helper: derive university keyword from ancestor chain ---
def get_university_keyword_by_id(birim_id: int) -> Optional[str]:
    """Walk up the YOKSIS parent chain and pick a university-looking keyword.
    Prefer English name (AdIng). Otherwise return Turkish folded to ASCII.
    """
    params_anc: Dict[str, Any] = {"id": birim_id}
    with engine.begin() as conn:
        df = pd.read_sql(SQL_GET_ANCESTORS, conn, params=cast(Mapping[str, Any], params_anc))
    if df.empty:
        return None
    # Prefer explicit English university names
    uni_en = df[df["AdIng"].fillna("").str.contains("UNIVERSITY", case=False, na=False)]
    if not uni_en.empty:
        return str(uni_en.iloc[0]["AdIng"])  # already ASCII-friendly
    # Otherwise use Turkish and fold diacritics
    uni_tr = df[df["Ad"].fillna("").str.contains("ÜNİVERSİTESİ|UNIVERSITESI|UNIVERSITE|ÜNİVERSİTE", case=False, na=False, regex=True)]
    if not uni_tr.empty:
        return fold_tr(str(uni_tr.iloc[0]["Ad"]))
    # Fallback to top ancestor folded
    top = df.iloc[-1]
    val = str(top.get("Ad")) if pd.notna(top.get("Ad")) else str(top.get("AdIng"))
    return fold_tr(val)


def load_history_for_birim(
    birim_id: Optional[int],
    birim_adi: Optional[str],
    year_min: Optional[int],
    year_max: Optional[int],
) -> pd.DataFrame:
    # Resolve names to match against org.Contenta
    ad = None
    ading = None
    if birim_id is not None and not birim_adi:
        nm = get_birim_names_by_id(int(birim_id))
        ad = nm.get("Ad") or None
        ading = nm.get("AdIng") or None
    else:
        # If name provided, try it as both Ad and AdIng candidates
        ad = birim_adi
        ading = birim_adi

    params: Dict[str, Any] = {
        "ad": ad,
        "ading": ading,
        "ymin": year_min,
        "ymax": year_max,
    }
    with engine.begin() as conn:
        df = pd.read_sql(SQL_HISTORY_BY_BIRIM, conn, params=cast(Mapping[str, Any], params))

    # Fallback: if no direct name match, try university + department keywords
    if df.empty:
        # Build a base string from names (TR+EN), strip common filler words
        base = (ad or "") + " " + (ading or "")
        base_l = base.lower()
        fillers = [
            "anabilim dalı", "anabilim", "bilim dalı", "bölümü", "bolumu", "bölüm", "bolum",
            "fakültesi", "fakultesi", "enstitüsü", "enstitusu", "yüksekokulu", "yuksekokulu",
            "department of", "dept of", "dept.", "faculty of", "program",
            ",", "/", "-"
        ]
        for f in fillers:
            base_l = base_l.replace(f, " ")
        base_fold = fold_tr(base_l)
        raw_tokens = [t.strip() for t in base_l.split() if len(t.strip()) >= 5]
        fold_tokens = [t.strip() for t in base_fold.split() if len(t.strip()) >= 5] if base_fold else []
        tokens = []
        for t in raw_tokens + fold_tokens:
            if t not in tokens:
                tokens.append(t)
        # If nothing meaningful left, seed with common CS/CE tokens
        if not tokens:
            tokens = ["bilgisayar", "computer", "software", "informatics", "engineering", "science"]

        # University token from ancestor chain
        uni = get_university_keyword_by_id(int(birim_id)) if birim_id is not None else None

        def to_base_uni(u: Optional[str]) -> Optional[str]:
            if not u:
                return None
            ul = u.lower()
            for w in ["üniversitesi", "universitesi", "üniversite", "universite", "university", "universidad", "univ", "uni"]:
                ul = ul.replace(w, " ")
            return " ".join(ul.split())

        uni_base = to_base_uni(uni)

        params_kw: Dict[str, Any] = {
            "uni": uni,
            "uni_base": uni_base,
            "kw1": tokens[0] if len(tokens) > 0 else None,
            "kw2": tokens[1] if len(tokens) > 1 else None,
            "kw3": tokens[2] if len(tokens) > 2 else None,
            "ymin": year_min,
            "ymax": year_max,
        }
        with engine.begin() as conn:
            df = pd.read_sql(SQL_HISTORY_BY_KEYWORDS, conn, params=cast(Mapping[str, Any], params_kw))

    # Ensure dtypes
    if not df.empty:
        df["Yil"] = df["Yil"].astype(int)
        df["YayinSayisi"] = df["YayinSayisi"].astype(int)
    return df


def debug_birim_match(birim_id: int) -> Dict[str, Any]:
    nm = get_birim_names_by_id(int(birim_id))
    ad, ading = nm.get("Ad"), nm.get("AdIng")
    p: Dict[str, Any] = {"ad": ad, "ading": ading}
    with engine.begin() as conn:
        sample = pd.read_sql(SQL_MATCH_ORG_SAMPLE, conn, params=cast(Mapping[str, Any], p))
        years  = pd.read_sql(SQL_MATCH_YEAR_COUNTS, conn, params=cast(Mapping[str, Any], p))
    return {
        "birim_id": int(birim_id),
        "Ad": ad,
        "AdIng": ading,
        "org_sample": sample["Contenta"].head(20).tolist() if not sample.empty else [],
        "year_counts": years.to_dict(orient="records") if not years.empty else []
    }

# --- Helper: debug keyword fallback for birim ---
def debug_keywords_for_birim(birim_id: Optional[int], birim_adi: Optional[str]):
    # Build base tokens exactly like in load_history_for_birim fallback
    ad = None; ading = None
    if birim_id is not None and not birim_adi:
        nm = get_birim_names_by_id(int(birim_id))
        ad = nm.get("Ad") or None
        ading = nm.get("AdIng") or None
    else:
        ad = birim_adi; ading = birim_adi

    base = (ad or "") + " " + (ading or "")
    base_l = base.lower()
    fillers = [
        "anabilim dalı", "anabilim", "bilim dalı", "bölümü", "bolumu", "bölüm", "bolum",
        "fakültesi", "fakultesi", "enstitüsü", "enstitusu", "yüksekokulu", "yuksekokulu",
        "department of", "dept of", "dept.", "faculty of", "program",
        ",", "/", "-"
    ]
    for f in fillers:
        base_l = base_l.replace(f, " ")
    base_fold = fold_tr(base_l)
    raw_tokens = [t.strip() for t in base_l.split() if len(t.strip()) >= 5]
    fold_tokens = [t.strip() for t in base_fold.split() if len(t.strip()) >= 5] if base_fold else []
    tokens = []
    for t in raw_tokens + fold_tokens:
        if t not in tokens:
            tokens.append(t)
    if not tokens:
        tokens = ["bilgisayar", "computer", "software", "informatics", "engineering", "science"]

    uni = get_university_keyword_by_id(int(birim_id)) if birim_id is not None else None

    def to_base_uni(u: Optional[str]) -> Optional[str]:
        if not u:
            return None
        ul = u.lower()
        for w in ["üniversitesi", "universitesi", "üniversite", "universite", "university", "universidad", "univ", "uni"]:
            ul = ul.replace(w, " ")
        return " ".join(ul.split())

    uni_base = to_base_uni(uni)

    params_kw: Dict[str, Any] = {
        "uni": uni,
        "uni_base": uni_base,
        "kw1": tokens[0] if len(tokens) > 0 else None,
        "kw2": tokens[1] if len(tokens) > 1 else None,
        "kw3": tokens[2] if len(tokens) > 2 else None,
    }

    with engine.begin() as conn:
        sample = pd.read_sql(SQL_MATCH_ORG_SAMPLE_KW, conn, params=cast(Mapping[str, Any], params_kw))
        # Also compute year counts like fallback query
        params_kw_years: Dict[str, Any] = {**params_kw, "ymin": None, "ymax": None}
        years = pd.read_sql(SQL_HISTORY_BY_KEYWORDS, conn, params=cast(Mapping[str, Any], params_kw_years))
    return {
        "birim_id": birim_id,
        "birim_adi": birim_adi,
        "university": uni,
        "university_base": uni_base,
        "keywords": [params_kw["kw1"], params_kw["kw2"], params_kw["kw3"]],
        "org_sample_kw": sample.to_dict(orient="records") if not sample.empty else [],
        "year_counts_kw": years.to_dict(orient="records") if not years.empty else []
    }

# === Field/Area-based data loaders ===
def load_history_for_field(alan_kw: str, year_min: Optional[int], year_max: Optional[int]) -> pd.DataFrame:
    """Yearly counts filtered only by research field keyword(s)."""
    alan_kw = (alan_kw or "").strip()
    if not alan_kw:
        return pd.DataFrame(columns=["Yil", "YayinSayisi"])
    cols = get_hit_text_columns()
    if not cols:
        return pd.DataFrame(columns=["Yil", "YayinSayisi"])
    # Build dynamic WHERE with available columns, bracket column names for SQL Server safety
    or_parts = [f"LOWER(ISNULL(wh.[{c}], '')) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw) COLLATE Turkish_CI_AI + '%'" for c in cols]
    where_fields = "(" + " OR ".join(or_parts) + ")"
    sql = f"""
        SELECT wh.SourcePublishYear AS Yil, COUNT(*) AS YayinSayisi
        FROM dbo.WOSHit wh
        WHERE {where_fields}
          AND (:ymin IS NULL OR wh.SourcePublishYear >= :ymin)
          AND (:ymax IS NULL OR wh.SourcePublishYear <= :ymax)
        GROUP BY wh.SourcePublishYear
        ORDER BY wh.SourcePublishYear
    """
    params = {"kw": alan_kw, "ymin": year_min, "ymax": year_max}
    with engine.begin() as conn:
        df = pd.read_sql(text(sql), conn, params=cast(Mapping[str, Any], params))
    if not df.empty:
        df["Yil"] = df["Yil"].astype(int)
        df["YayinSayisi"] = df["YayinSayisi"].astype(int)
    return df


def load_history_for_birim_field(
    birim_id: Optional[int], birim_adi: Optional[str], alan_kw: str,
    year_min: Optional[int], year_max: Optional[int],
) -> pd.DataFrame:
    """Yearly counts for intersection: (birim) AND (field keyword)."""
    alan_kw = (alan_kw or "").strip()
    if not alan_kw:
        return pd.DataFrame(columns=["Yil", "YayinSayisi"])
    cols = get_hit_text_columns()
    if not cols:
        return pd.DataFrame(columns=["Yil", "YayinSayisi"])

    # Resolve birim names (same as load_history_for_birim)
    ad = None; ading = None
    if birim_id is not None and not birim_adi:
        nm = get_birim_names_by_id(int(birim_id))
        ad = nm.get("Ad") or None
        ading = nm.get("AdIng") or None
    else:
        ad = birim_adi; ading = birim_adi

    # Field filter
    or_parts = [f"LOWER(ISNULL(wh.[{c}], '')) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw) COLLATE Turkish_CI_AI + '%'" for c in cols]
    where_fields = "(" + " OR ".join(or_parts) + ")"

    # Birim filter (same org.Contenta LIKE logic)
    birim_like = """
        (
            (:ad IS NOT NULL AND (
                LOWER(org.Contenta) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:ad)    COLLATE Turkish_CI_AI + '%'
                OR LOWER(:ad)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(org.Contenta) COLLATE Turkish_CI_AI + '%'
            ))
            OR
            (:ading IS NOT NULL AND (
                LOWER(org.Contenta) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:ading) COLLATE Turkish_CI_AI + '%'
                OR LOWER(:ading) COLLATE Turkish_CI_AI LIKE '%' + LOWER(org.Contenta) COLLATE Turkish_CI_AI + '%'
            ))
        )
    """

    sql = f"""
        SELECT wh.SourcePublishYear AS Yil, COUNT(*) AS YayinSayisi
        FROM dbo.WOSHit wh
        JOIN dbo.WosAddress wa    ON wa.HitId = wh.HitId
        JOIN dbo.WosAdressOrg org ON org.AddressId = wa.AddressId
        WHERE {where_fields} AND {birim_like}
          AND (:ymin IS NULL OR wh.SourcePublishYear >= :ymin)
          AND (:ymax IS NULL OR wh.SourcePublishYear <= :ymax)
        GROUP BY wh.SourcePublishYear
        ORDER BY wh.SourcePublishYear
    """
    params = {"kw": alan_kw, "ad": ad, "ading": ading, "ymin": year_min, "ymax": year_max}
    with engine.begin() as conn:
        df = pd.read_sql(text(sql), conn, params=cast(Mapping[str, Any], params))
    if not df.empty:
        df["Yil"] = df["Yil"].astype(int)
        df["YayinSayisi"] = df["YayinSayisi"].astype(int)
        return df

    # --- Fallback: strict org.Contenta + field yielded nothing.
    # Relax birim matching like `load_history_for_birim` (university + tokens),
    # but keep the field filter intact so we still require the given alan_kw.
    try:
        # Prepare tokens from birim name(s)
        ad = None; ading = None
        if birim_id is not None and not birim_adi:
            nm = get_birim_names_by_id(int(birim_id))
            ad = nm.get("Ad") or None
            ading = nm.get("AdIng") or None
        else:
            ad = birim_adi; ading = birim_adi

        base = (ad or "") + " " + (ading or "")
        base_l = base.lower()
        fillers = [
            "anabilim dalı", "anabilim", "bilim dalı", "bölümü", "bolumu", "bölüm", "bolum",
            "fakültesi", "fakultesi", "enstitüsü", "enstitusu", "yüksekokulu", "yuksekokulu",
            "department of", "dept of", "dept.", "faculty of", "program",
            ",", "/", "-"
        ]
        for f in fillers:
            base_l = base_l.replace(f, " ")
        base_fold = fold_tr(base_l)
        raw_tokens  = [t.strip() for t in base_l.split() if len(t.strip()) >= 5]
        fold_tokens = [t.strip() for t in (base_fold.split() if base_fold else []) if len(t.strip()) >= 5]
        tokens: list[str] = []
        for t in raw_tokens + fold_tokens:
            if t not in tokens:
                tokens.append(t)
        if not tokens:
            tokens = ["bilgisayar", "computer", "software", "informatics", "engineering", "science"]

        # University keyword from ancestor chain
        uni = get_university_keyword_by_id(int(birim_id)) if birim_id is not None else None

        def to_base_uni(u: Optional[str]) -> Optional[str]:
            if not u:
                return None
            ul = u.lower()
            for w in ["üniversitesi", "universitesi", "üniversite", "universite", "university", "universidad", "univ", "uni"]:
                ul = ul.replace(w, " ")
            return " ".join(ul.split())

        uni_base = to_base_uni(uni)

        # Field filter (same style as above)
        or_parts = [f"LOWER(ISNULL(wh.[{c}], '')) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw) COLLATE Turkish_CI_AI + '%'" for c in cols]
        where_fields_fb = "(" + " OR ".join(or_parts) + ")"

        # Relaxed birim filter copied from SQL_HISTORY_BY_KEYWORDS
        birim_relaxed = """
            (
                :uni IS NULL
                OR LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni)      COLLATE Turkish_CI_AI + '%'
                OR LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni_base) COLLATE Turkish_CI_AI + '%'
                OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni)      COLLATE Turkish_CI_AI + '%'
                OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni_base) COLLATE Turkish_CI_AI + '%'
                OR LOWER(wa.city)         COLLATE Turkish_CI_AI LIKE '%' + LOWER(:uni_base) COLLATE Turkish_CI_AI + '%'
            )
            AND (
                :kw1 IS NULL AND :kw2 IS NULL AND :kw3 IS NULL
                OR ( :kw1 IS NOT NULL AND (
                        LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw1) COLLATE Turkish_CI_AI + '%'
                     OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw1) COLLATE Turkish_CI_AI + '%'
                ))
                OR ( :kw2 IS NOT NULL AND (
                        LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw2) COLLATE Turkish_CI_AI + '%'
                     OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw2) COLLATE Turkish_CI_AI + '%'
                ))
                OR ( :kw3 IS NOT NULL AND (
                        LOWER(org.Contenta)    COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw3) COLLATE Turkish_CI_AI + '%'
                     OR LOWER(wa.full_address) COLLATE Turkish_CI_AI LIKE '%' + LOWER(:kw3) COLLATE Turkish_CI_AI + '%'
                ))
            )
        """

        sql_fb = f"""
            SELECT wh.SourcePublishYear AS Yil, COUNT(*) AS YayinSayisi
            FROM dbo.WOSHit wh
            JOIN dbo.WosAddress wa    ON wa.HitId = wh.HitId
            JOIN dbo.WosAdressOrg org ON org.AddressId = wa.AddressId
            WHERE {where_fields_fb} AND {birim_relaxed}
              AND (:ymin IS NULL OR wh.SourcePublishYear >= :ymin)
              AND (:ymax IS NULL OR wh.SourcePublishYear <= :ymax)
            GROUP BY wh.SourcePublishYear
            ORDER BY wh.SourcePublishYear
        """

        params_fb = {
            "kw": alan_kw,
            "uni": uni,
            "uni_base": uni_base,
            "kw1": tokens[0] if len(tokens) > 0 else None,
            "kw2": tokens[1] if len(tokens) > 1 else None,
            "kw3": tokens[2] if len(tokens) > 2 else None,
            "ymin": year_min,
            "ymax": year_max,
        }
        with engine.begin() as conn:
            df_fb = pd.read_sql(text(sql_fb), conn, params=cast(Mapping[str, Any], params_fb))
        if not df_fb.empty:
            df_fb["Yil"] = df_fb["Yil"].astype(int)
            df_fb["YayinSayisi"] = df_fb["YayinSayisi"].astype(int)
        return df_fb
    except Exception:
        # Any failure in fallback: return original (possibly empty) df
        return df

# === Modeling helpers ===

def forecast_years(
    df_hist: pd.DataFrame,
    years_ahead: int = 3,
    model: str = "auto",
) -> Dict[str, Any]:
    """Create a forecast for the next N years.
    Returns a dict with keys: model, history_df, forecast_df
    """
    if df_hist.empty:
        raise ValueError("Seçilen birim için tarihsel veri bulunamadı.")

    # Build a continuous yearly series (fill missing years with 0)
    start_y = int(df_hist["Yil"].min())
    end_y = int(df_hist["Yil"].max())
    years_idx = pd.Index(range(start_y, end_y + 1), name="Yil")
    s = df_hist.set_index("Yil")["YayinSayisi"].reindex(years_idx, fill_value=0)
    # Work in logs to avoid negative predictions leading to zero after clipping
    s_f = np.asarray(s.values, dtype=float)
    y_log = np.log1p(s_f)

    # Note about how the future start year is chosen
    current_year = datetime.datetime.now().year
    note_msg = "Her şey yolunda"
    if end_y < current_year:
        # If historical data ends before the current year, explain why forecast years may look in the past
        note_msg = (
            f"Uyarı: Verideki son yıl {end_y}. Tahmin edilen yıllar {end_y + 1}’den başlar; "
            f"bu nedenle şu anki yıla ({current_year}) göre geçmişte görünebilir."
        )

    # Resolve model selection similar to analiz.py (Prophet tercih, yoksa linear)
    if model == "auto":
        model = "prophet" if HAS_PROPHET else "linear"

    if model == "prophet" and HAS_PROPHET:
        # Prophet yıllık veri: yıl başlangıcı (YS) kullan, böylece tarih karşılaştırmaları tutarlı olsun
        df_p = pd.DataFrame({
            "ds": pd.to_datetime(s.index.astype(str) + "-01-01"),
            "y": y_log,
        })
        m = Prophet(yearly_seasonality=False, daily_seasonality=False)  # type: ignore
        m.fit(df_p)

        # Gelecek yılları, son tarihsel yıldan başlayarak yılbaşı (YS) olarak üret
        last_year = int(s.index.max())
        future_years = list(range(last_year + 1, last_year + 1 + int(years_ahead)))
        if not future_years:
            raise ValueError("Gelecek yıl seti boş.")
        # Build future dates explicitly to avoid dtype concat warnings
        future_dates = [f"{int(y)}-01-01" for y in future_years]
        future = pd.DataFrame({"ds": pd.to_datetime(future_dates)})
        fc = m.predict(future)

        yhat = np.expm1(np.asarray(fc["yhat"], dtype=float))
        out_fc = pd.DataFrame({
            "Yil": future_years,
            "YayinSayisi": pd.Series(yhat, dtype="float64")
        })
        return {
            "model": "prophet",
            "history_df": pd.DataFrame({"Yil": s.index.astype(int), "YayinSayisi": np.asarray(s.values, dtype=float)}),
            "forecast_df": out_fc,
            "note": note_msg,
        }

    # Fallback: simple Linear Regression on year -> count
    if not HAS_SKLEARN:
        # Pure-numpy fallback if sklearn missing; fit in log-space
        years_arr = np.asarray(s.index.to_numpy(), dtype=float)
        coef = np.polyfit(years_arr, y_log, 1)
        future_years_np = np.arange(int(s.index.max()) + 1, int(s.index.max()) + 1 + years_ahead, dtype=int)
        y_pred_log = coef[0] * future_years_np.astype(float) + coef[1]
        y_pred = np.expm1(y_pred_log)
        out_fc = pd.DataFrame({
            "Yil": future_years_np.astype(int),
            "YayinSayisi": pd.Series(y_pred, dtype="float64")
        })
        model_name = "linear(np)"
        return {
            "model": model_name,
            "history_df": s.reset_index(name="YayinSayisi").assign(YayinSayisi=lambda d: d["YayinSayisi"].astype(float)),
            "forecast_df": out_fc,
            "note": note_msg,
        }
    else:
        # Import here to keep runtime optional and silence type checkers
        from sklearn.linear_model import LinearRegression as _LR  # type: ignore
        reg = _LR()  # type: ignore[reportPossiblyUnboundVariable]
        X = np.asarray(s.index.to_numpy(), dtype=float).reshape(-1, 1)
        y = y_log
        reg.fit(X, y)
        future_years_np = np.arange(int(s.index.max()) + 1,
                                    int(s.index.max()) + 1 + years_ahead,
                                    dtype=int)
        Xf = future_years_np.astype(float).reshape(-1, 1)
        y_pred = np.expm1(np.asarray(reg.predict(Xf), dtype=float))
        out_fc = pd.DataFrame(
            {
                "Yil": future_years_np.astype(int),
                "YayinSayisi": pd.Series(y_pred, dtype="float64")
            }
        )
        model_name = "linear"
        return {
            "model": model_name,
            "history_df": s.reset_index(name="YayinSayisi").assign(YayinSayisi=lambda d: d["YayinSayisi"].astype(float)),
            "forecast_df": out_fc,
            "note": note_msg,
        }

# === API Routes ===
@app.get("/birimler", tags=["Birimler"])
def get_birimler(
    response: Response,
    q: Optional[str] = Query(None, description="İsme göre ara (LIKE) — alfabetik sıralı"),
    limit: int = Query(20, ge=1, le=100, description="Döndürülecek maksimum birim sayısı"),
) -> List[Dict[str, Any]]:
    try:
        key = _cache_key_birimler(q, None, limit)
        cached = _cache_get_birimler(key)
        if cached is not None and not cached.empty:
            df = cached.copy()
        else:
            df = list_birimler_with_counts(q, limit=limit)
            if not df.empty:
                _cache_set_birimler(key, df)
        if df.empty:
            raise HTTPException(status_code=404, detail="Birim bulunamadı")
        if not q or len(q.strip()) < 2:
            response.headers["X-Query-Note"] = "Short/empty query; limited to small result set"
            df = df.head(min(len(df), max(5, limit)))
        # ensure YayinSayisi is not returned even if present
        name_map = {c.lower(): c for c in df.columns}
        if "yayinsayisi" in name_map:
            df = df.drop(columns=[name_map["yayinsayisi"]])
        return cast(List[Dict[str, Any]], df.to_dict(orient="records"))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"/birimler hata: {e}")

# --- Helper: search attributes table for alanlar (distinct fields) ---
def search_attributes_table(q: str, limit: int = 50) -> List[Dict[str, Any]]:
    """
    Optional source: distinct alanlar `dbo.WOSHitAttributes` tablosundan.
    Döner: {"alan": field, "count": 0, "source_columns": ["WOSHitAttributes.field"], "id": <db id>}
    Eğer tablo/yetki yoksa sessizce [] döner.
    """
    q = (q or "").strip()
    if not q:
        return []
    try:
        sql = text(f"""
            SELECT TOP {int(limit)} id, field
            FROM dbo.WOSHitAttributes
            WHERE field IS NOT NULL AND field <> ''
              AND (LOWER(field) LIKE '%' + LOWER(:q) + '%')
            ORDER BY field
        """)
        with engine.begin() as conn:
            df = pd.read_sql(sql, conn, params={"q": q})
        if df.empty:
            return []
        items: List[Dict[str, Any]] = []
        for _, r in df.iterrows():
            items.append({
                "alan": str(r["field"]),
                "count": 0,  # sayımı WOSHit taramasından alıyoruz; yoksa 0 kalır
                "source_columns": ["WOSHitAttributes.field"],
                "id": int(r["id"].item()),
            })
        return items
    except Exception:
        # tablo olmayabilir / yetki olmayabilir → sessizce pas geç
        return []

# --- Alanlar distinct list endpoint ---
@app.get("/alanlar", response_model=AlanListResponse, tags=["Alan"])
def get_alanlar(
    q: str = Query(..., description="Alan adı/anahtar kelime (örn: artificial, medicine, computer)"),
    limit: int = Query(50, ge=1, le=200, description="Döndürülecek farklı alan sayısı (en fazla 200)")
) -> AlanListResponse:
    # 1) WOSHit'te taranabilir metin kolonları
    cols = get_hit_text_columns()
    # 2) İki kaynaktan topla: (a) WOSHit taraması, (b) varsa WOSHitAttributes listesi
    items_hit: List[Dict[str, Any]] = []
    if cols:
        try:
            items_hit = search_distinct_fields(q, limit=limit * 2)  # birleştirme öncesi fazla çek
        except Exception:
            logging.exception("/alanlar (WOSHit) taraması sırasında hata")
            items_hit = []
    else:
        logging.warning("WOSHit üzerinde taranacak metin sütunu bulunamadı; yalnızca WOSHitAttributes kullanılacak.")

    items_attr = search_attributes_table(q, limit=limit * 2)

    # 3) Birleştir & öncelik: aynı 'alan' için DB id'si varsa onu kullan, yoksa sentetik id kalsın
    by_key: Dict[str, Dict[str, Any]] = {}
    def _key(s: str) -> str:
        return (fold_tr(s) or s).strip().lower()

    for it in items_hit:
        by_key[_key(it["alan"])] = dict(it)

    for it in items_attr:
        k = _key(it["alan"])
        if k in by_key:
            # varsa DB id'yi bindir, kaynak bilgisini birleştir
            merged = by_key[k]
            if it.get("id") is not None:
                merged["id"] = it["id"]
            merged["source_columns"] = sorted(list(set(merged.get("source_columns", [])) | set(it.get("source_columns", []))))
            by_key[k] = merged
        else:
            by_key[k] = dict(it)

    # 4) Sıralama: önce count (azalan), sonra alfabetik
    merged_items = list(by_key.values())
    merged_items.sort(key=lambda x: (-int(x.get("count", 0)), str(x.get("alan", "")).lower()))
    merged_items = merged_items[:limit]

    if not merged_items:
        raise HTTPException(status_code=404, detail="Eşleşen alan bulunamadı")

    return AlanListResponse(items=[AlanItem(**it) for it in merged_items])


# Debug: hangi sütunlar taranıyor?
@app.get("/debug/hit-columns", tags=["Debug"], include_in_schema=False)
def debug_hit_columns():
    """WOSHit üzerinde taranan metin sütunlarını döndürür."""
    cols = get_hit_text_columns()
    return {"columns": cols, "count": len(cols)}


# --- New debug endpoints for birim match and birim keywords ---
@app.get("/debug/birim-match", tags=["Debug"], include_in_schema=False)
def route_debug_birim_match(birim_id: int):
    return debug_birim_match(birim_id)

@app.get("/debug/birim-keywords", tags=["Debug"], include_in_schema=False)
def route_debug_birim_keywords(birim_id: Optional[int] = None, birim_adi: Optional[str] = None):
    return debug_keywords_for_birim(birim_id, birim_adi)

@app.get("/history/birim", tags=["Geçmiş"])
def get_history(
    birim_id: Optional[str] = Query(
        None,
        description=(
            "Tek veya çoklu YOKSİS birim ID. Çoklu için virgül ile yazın: '107211,107463' "
            "veya aynı parametreyi tekrarlayın: ?birim_id=107211&amp;birim_id=107463"
        ),
    ),
    birim_adi: Optional[str] = Query(
        None,
        description="Tek birim için ad (tam/kısmi). birim_id yoksa kullanılır.",
    ),
    year_min: Optional[int] = Query(None),
    year_max: Optional[int] = Query(None),
) -> Any:
    """
    Yıllık geçmiş yayın sayılarını döndürür.\n\n
    Kullanım:\n- Tek birim: `/history/birim?birim_id=107211` \n- Çoklu birim: `/history/birim?birim_id=107211,107463` → `{"summary": [...], "items": [...]}`\n- İsimle: `/history/birim?birim_adi=Bilgisayar%20Yazılımı`\n- Yıl filtresi: `year_min`, `year_max`\n"""
    # Çoklu birim_id desteği (virgül veya tekrar parametre desteği)
    ids: List[int] = []
    if birim_id:
        # Split by comma or whitespace
        for part in re.split(r"[,\s]+", str(birim_id).strip()):
            if part:
                try:
                    ids.append(int(part))
                except ValueError:
                    # ignore non-integer tokens silently
                    pass

    if ids and len(ids) > 1:
        # build both per-birim and total in one pass
        items_list = []
        frames = []
        for bid in ids:
            df_i = load_history_for_birim(bid, None, year_min, year_max)
            if df_i.empty:
                continue
            # collect per-birim item
            nm = get_birim_names_by_id(bid)
            birim_adi_val = nm.get("Ad") or nm.get("AdIng")
            rows_i = df_i[["Yil", "YayinSayisi"]].itertuples(index=False, name=None)
            series_i = [ForecastPoint(yil=int(y), deger=float(v)) for (y, v) in rows_i]
            items_list.append({
                "birim_id": bid,
                "birim_adi": birim_adi_val,
                "series": series_i,
            })
            frames.append(df_i)

        if not frames:
            raise HTTPException(status_code=404, detail="Veri bulunamadı")

        df_total = pd.concat(frames, ignore_index=True)
        df_total = (
            df_total.groupby("Yil", as_index=False, sort=True)
            .agg({"YayinSayisi": "sum"})
        )
        rows_sum = df_total[["Yil", "YayinSayisi"]].itertuples(index=False, name=None)
        summary = [ForecastPoint(yil=int(y), deger=float(v)) for (y, v) in rows_sum]

        # Varsayılan politika: her zaman hem toplam hem tekil serileri döndür
        return {"summary": summary, "items": items_list}
    else:
        single_id = ids[0] if ids else None
        df = load_history_for_birim(single_id, birim_adi, year_min, year_max)
        if df.empty:
            raise HTTPException(status_code=404, detail="Veri bulunamadı")
        rows_single = df[["Yil", "YayinSayisi"]].itertuples(index=False, name=None)
        return [ForecastPoint(yil=int(y), deger=float(v)) for (y, v) in rows_single]




# === FIELD/ALAN endpoints ===

@app.get("/history/alan", tags=["Geçmiş"])
def get_history_alan(
    alan_kw: Optional[str] = Query(None, description="Alan/field anahtar kelimesi (ör: 'artificial intelligence')"),
    alan_id: Optional[int] = Query(None, description="Alan/field id: DB id (dbo.WOSHitAttributes.id) veya /alanlar'dan gelen sentetik id"),
    year_min: Optional[int] = Query(None),
    year_max: Optional[int] = Query(None),
) -> List[ForecastPoint]:
    # If both alan_kw and alan_id are None, error
    if alan_kw is None and alan_id is None:
        raise HTTPException(status_code=400, detail="alan_kw or alan_id required")
    resolved_kw = alan_kw
    if alan_id is not None:
        # 1) Try DB-backed id first
        db_kw: Optional[str] = None
        try:
            with engine.begin() as conn:
                row = conn.execute(
                    text("SELECT field FROM dbo.WOSHitAttributes WHERE id = :id"),
                    {"id": alan_id}
                ).fetchone()
            if row and row[0]:
                db_kw = str(row[0])
        except Exception:
            db_kw = None

        if db_kw:
            resolved_kw = db_kw
        else:
            # 2) Fallback: treat alan_id as synthetic id coming from /alanlar
            syn_kw = resolve_kw_by_synthetic_id(int(alan_id))
            if syn_kw:
                resolved_kw = syn_kw
            else:
                raise HTTPException(
                    status_code=400,
                    detail="alan_id tanınamadı. DB id (dbo.WOSHitAttributes.id) veya /alanlar'dan gelen sentetik id kullanın."
                )
    df = load_history_for_field(cast(str, resolved_kw or ""), year_min, year_max)
    if df.empty:
        raise HTTPException(status_code=404, detail="Alan için veri bulunamadı")
    rows = df[["Yil", "YayinSayisi"]].itertuples(index=False, name=None)
    return [ForecastPoint(yil=int(y), deger=float(v)) for (y, v) in rows]


@app.get("/history/birim-alan", tags=["Geçmiş"])
def get_history_birim_alan(
    birim_id: Optional[int] = Query(None),
    birim_adi: Optional[str] = Query(None),
    alan_kw: Optional[str] = Query(None, description="Alan/field anahtar kelimesi"),
    alan_id: Optional[int] = Query(None, description="Alan/field id: DB id (dbo.WOSHitAttributes.id) veya /alanlar'dan gelen sentetik id"),
    year_min: Optional[int] = Query(None),
    year_max: Optional[int] = Query(None),
) -> List[ForecastPoint]:
    # Zorunlu: alan_kw veya alan_id'den en az biri gelmeli
    if alan_kw is None and alan_id is None:
        raise HTTPException(status_code=400, detail="alan_kw or alan_id required")

    # alan_id verildiyse önce DB id, yoksa sentetik id üzerinden anahtar çözümlenir
    resolved_kw = alan_kw
    if alan_id is not None:
        db_kw: Optional[str] = None
        try:
            with engine.begin() as conn:
                row = conn.execute(
                    text("SELECT field FROM dbo.WOSHitAttributes WHERE id = :id"),
                    {"id": alan_id}
                ).fetchone()
            if row and row[0]:
                db_kw = str(row[0])
        except Exception:
            db_kw = None

        if db_kw:
            resolved_kw = db_kw
        else:
            syn_kw = resolve_kw_by_synthetic_id(int(alan_id))
            if syn_kw:
                resolved_kw = syn_kw
            else:
                raise HTTPException(
                    status_code=400,
                    detail="alan_id tanınamadı. DB id (dbo.WOSHitAttributes.id) veya /alanlar'dan gelen sentetik id kullanın."
                )

    df = load_history_for_birim_field(birim_id, birim_adi, cast(str, resolved_kw), year_min, year_max)
    if df.empty:
        raise HTTPException(status_code=404, detail="Kesişim için veri bulunamadı")
    rows = df[["Yil", "YayinSayisi"]].itertuples(index=False, name=None)
    return [ForecastPoint(yil=int(y), deger=float(v)) for (y, v) in rows]


@app.post("/forecast/alan", response_model=FieldForecastResponse, tags=["Tahmin"])
def post_forecast_alan(
    alan_kw: Optional[str] = Query(None, description="Alan/field anahtar kelimesi"),
    alan_id: Optional[int] = Query(None, description="Alan/field id: DB id (dbo.WOSHitAttributes.id) veya /alanlar'dan gelen sentetik id"),
    years_ahead: Optional[int] = Query(None, ge=1, le=10),
    target_year: Optional[int] = Query(None, description="Belirli bir yıl için tahmin istenirse (years_ahead yerine)"),
    year_min: Optional[int] = Query(None),
    year_max: Optional[int] = Query(None),
):
    # If both alan_kw and alan_id are None, error
    if alan_kw is None and alan_id is None:
        raise HTTPException(status_code=400, detail="alan_kw or alan_id required")
    resolved_kw = alan_kw
    if alan_id is not None:
        # 1) Try DB-backed id first
        db_kw: Optional[str] = None
        try:
            with engine.begin() as conn:
                row = conn.execute(
                    text("SELECT field FROM dbo.WOSHitAttributes WHERE id = :id"),
                    {"id": alan_id}
                ).fetchone()
            if row and row[0]:
                db_kw = str(row[0])
        except Exception:
            db_kw = None

        if db_kw:
            resolved_kw = db_kw
        else:
            # 2) Fallback: treat alan_id as synthetic id coming from /alanlar
            syn_kw = resolve_kw_by_synthetic_id(int(alan_id))
            if syn_kw:
                resolved_kw = syn_kw
            else:
                raise HTTPException(
                    status_code=400,
                    detail="alan_id tanınamadı. DB id (dbo.WOSHitAttributes.id) veya /alanlar'dan gelen sentetik id kullanın."
                )
    df_hist = load_history_for_field(cast(str, resolved_kw or ""), year_min, year_max)
    if df_hist.empty:
        raise HTTPException(status_code=404, detail="Alan için tarihsel veri bulunamadı")

    # En az biri zorunlu: years_ahead veya target_year
    if target_year is None and years_ahead is None:
        raise HTTPException(
            status_code=400,
            detail="years_ahead veya target_year parametrelerinden en az biri zorunludur."
        )

    # hedef yıl verilmişse years_ahead'i buna göre ayarla; değilse doğrudan years_ahead kullan
    if target_year is not None:
        last_year = int(df_hist["Yil"].max())
        delta = int(target_year) - last_year
        if delta < 1:
            raise HTTPException(
                status_code=400,
                detail=f"target_year {target_year} son tarihsel yıl {last_year}’dan büyük olmalı"
            )
        _years_ahead = min(delta, 10)
    else:
        _years_ahead = max(1, min(int(years_ahead), 10))  # type: ignore[arg-type]

    # Prophet
    prophet_model = None
    prophet_note: Optional[str] = None
    prophet_list: Optional[List[ForecastPoint]] = None
    if HAS_PROPHET:
        try:
            out_p = forecast_years(df_hist, years_ahead=_years_ahead, model="prophet")
            prophet_model = str(out_p["model"])
            rows_p = out_p["forecast_df"][ ["Yil","YayinSayisi"] ].itertuples(index=False, name=None)
            prophet_list = [ForecastPoint(yil=int(y), deger=float(v)) for (y, v) in rows_p]
            prophet_note = str(out_p.get("note", "Her şey yolunda"))
        except Exception as e:
            prophet_list = []
            prophet_note = f"Prophet hata: {e}"
    else:
        prophet_note = "Prophet kurulu değil"

    # Linear (her zaman)
    out_l = forecast_years(df_hist, years_ahead=_years_ahead, model="linear")
    rows_l = out_l["forecast_df"][ ["Yil","YayinSayisi"] ].itertuples(index=False, name=None)
    linear_list = [ForecastPoint(yil=int(y), deger=float(v)) for (y, v) in rows_l]

    return FieldForecastResponse(
        alan=str(resolved_kw or ""),
        prophet_model=prophet_model,
        prophet_forecast=prophet_list,
        prophet_note=prophet_note,
        linear_model=str(out_l["model"]),
        linear_forecast=linear_list,
    )


@app.post("/forecast/birim-alan", response_model=BirimAlanForecastResponse, tags=["Tahmin"])
def post_forecast_birim_alan(
    birim_id: Optional[int] = Query(None),
    birim_adi: Optional[str] = Query(None),
    alan_kw: Optional[str] = Query(None, description="Alan/field anahtar kelimesi"),
    alan_id: Optional[int] = Query(None, description="Alan/field id: DB id (dbo.WOSHitAttributes.id) veya /alanlar'dan gelen sentetik id"),
    years_ahead: Optional[int] = Query(None, ge=1, le=10),
    target_year: Optional[int] = Query(None, description="Belirli bir yıl için tahmin istenirse (years_ahead yerine)"),
    year_min: Optional[int] = Query(None),
    year_max: Optional[int] = Query(None),
):
    # alan_kw veya alan_id parametrelerinden en az biri zorunlu
    if alan_kw is None and alan_id is None:
        raise HTTPException(status_code=400, detail="alan_kw or alan_id required")

    # alan_id verildiyse keyword'ü çöz
    resolved_kw = alan_kw
    if alan_id is not None:
        db_kw: Optional[str] = None
        try:
            with engine.begin() as conn:
                row = conn.execute(
                    text("SELECT field FROM dbo.WOSHitAttributes WHERE id = :id"),
                    {"id": alan_id}
                ).fetchone()
            if row and row[0]:
                db_kw = str(row[0])
        except Exception:
            db_kw = None

        if db_kw:
            resolved_kw = db_kw
        else:
            syn_kw = resolve_kw_by_synthetic_id(int(alan_id))
            if syn_kw:
                resolved_kw = syn_kw
            else:
                raise HTTPException(
                    status_code=400,
                    detail="alan_id tanınamadı. DB id (dbo.WOSHitAttributes.id) veya /alanlar'dan gelen sentetik id kullanın."
                )

    # Tarihsel kesişim
    df_hist = load_history_for_birim_field(birim_id, birim_adi, cast(str, resolved_kw), year_min, year_max)
    if df_hist.empty:
        raise HTTPException(status_code=404, detail="Kesişim için tarihsel veri bulunamadı")

    # En az biri zorunlu: years_ahead veya target_year
    if target_year is None and years_ahead is None:
        raise HTTPException(
            status_code=400,
            detail="years_ahead veya target_year parametrelerinden en az biri zorunludur."
        )

    if target_year is not None:
        last_year = int(df_hist["Yil"].max())
        delta = int(target_year) - last_year
        if delta < 1:
            raise HTTPException(
                status_code=400,
                detail=f"target_year {target_year} son tarihsel yıl {last_year}’dan büyük olmalı"
            )
        _years_ahead = min(delta, 10)
    else:
        _years_ahead = max(1, min(int(years_ahead), 10))  # type: ignore[arg-type]

    # Prophet
    prophet_model = None
    prophet_note: Optional[str] = None
    prophet_list: Optional[List[ForecastPoint]] = None
    if HAS_PROPHET:
        try:
            out_p = forecast_years(df_hist, years_ahead=_years_ahead, model="prophet")
            prophet_model = str(out_p["model"])
            rows_p = out_p["forecast_df"][ ["Yil","YayinSayisi"] ].itertuples(index=False, name=None)
            prophet_list = [ForecastPoint(yil=int(y), deger=float(v)) for (y, v) in rows_p]
            prophet_note = str(out_p.get("note", "Her şey yolunda"))
        except Exception as e:
            prophet_list = []
            prophet_note = f"Prophet hata: {e}"
    else:
        prophet_note = "Prophet kurulu değil"

    # Linear
    out_l = forecast_years(df_hist, years_ahead=_years_ahead, model="linear")
    rows_l = out_l["forecast_df"][ ["Yil","YayinSayisi"] ].itertuples(index=False, name=None)
    linear_list = [ForecastPoint(yil=int(y), deger=float(v)) for (y, v) in rows_l]

    # Birim adı
    nm = get_birim_names_by_id(int(birim_id)) if birim_id is not None else {"Ad": birim_adi, "AdIng": None}
    birim_name = (nm.get("Ad") or nm.get("AdIng") or (f"Birim {birim_id}" if birim_id is not None else (birim_adi or "")))

    return BirimAlanForecastResponse(
        birim=str(birim_name),
        alan=cast(str, resolved_kw),
        prophet_model=prophet_model,
        prophet_forecast=prophet_list,
        prophet_note=prophet_note,
        linear_model=str(out_l["model"]),
        linear_forecast=linear_list,
    )


# --- Existing forecast endpoint ---

@app.post("/forecast/birim", response_model=ForecastMultiResponse, tags=["Tahmin"])
def post_forecast(
    birim_id: Optional[int] = Query(None, description="Tek YÖKSİS birim ID"),
    birim_ids: Optional[List[int]] = Query(None, description="Birden fazla YÖKSİS birim ID (aynı parametreyi tekrar ederek)"),
    birim_adi: Optional[str] = Query(None, description="Birim adı (tam/kısmi). birim_id yoksa kullanılır."),
    year_min: Optional[int] = Query(None),
    year_max: Optional[int] = Query(None),
    years_ahead: Optional[int] = Query(None, ge=1, le=10, description="Kaç yıl ileri tahmin"),
    target_year: Optional[int] = Query(None, description="Belirli bir yıl için tahmin istenirse (years_ahead yerine)"),
) -> ForecastMultiResponse:
    """Tek veya çoklu birim için tahmin üretir. Artık **query parametreleri** ile çağrılır.
    Örnekler:
      - /forecast/birim?birim_id=107463&years_ahead=3  (çıktıda birim_id ve birim_adi birlikte döner)
      - /forecast/birim?birim_ids=107463&birim_ids=107211&target_year=2027
      - /forecast/birim?birim_adi=Bilgisayar%20Bilimleri&years_ahead=2
    """
    # 1) ID listesini derle (tek + çoklu)
    ids: List[int] = []
    if birim_ids:
        try:
            ids.extend([int(x) for x in birim_ids])
        except Exception:
            ids.extend([int(x) for x in birim_ids if str(x).isdigit()])
    if birim_id is not None:
        ids.append(int(birim_id))
    # de-duplicate (sıra korunur)
    ids = list(dict.fromkeys(ids))

    # Remove invalid IDs (e.g., 0 or negatives)
    ids = [i for i in ids if isinstance(i, int) and i > 0]

    if not ids and not birim_adi:
        raise HTTPException(status_code=400, detail="birim_id/birim_ids veya birim_adi zorunlu")

    # Sadece isim verilmişse bir kere çöz ve tek id ile devam et
    if not ids and birim_adi:
        df_b = list_birimler(birim_adi)
        if df_b.empty:
            raise HTTPException(status_code=404, detail="Birim bulunamadı")
        exact = df_b[df_b["BirimAdi"].str.lower() == birim_adi.lower()]
        if not exact.empty:
            ids = [int(exact.iloc[0]["BirimID"])]
        else:
            ids = [int(df_b.iloc[0]["BirimID"].item())]

    # En az biri zorunlu: years_ahead veya target_year
    if target_year is None and years_ahead is None:
        raise HTTPException(status_code=400, detail="years_ahead veya target_year parametrelerinden en az biri zorunludur.")

    out_items: List[ForecastPerBirim] = []

    for bid in ids:
        # Validate birim id and fetch name up-front
        nm_initial = get_birim_names_by_id(int(bid))
        birim_display_name = nm_initial.get("Ad") or nm_initial.get("AdIng")
        if not birim_display_name:
            # ID is not present in YoksisBirim → explicit error instead of null name in response
            raise HTTPException(status_code=404, detail=f"Birim ID {bid} bulunamadı")
        try:
            df_hist = load_history_for_birim(int(bid), None, year_min, year_max)
            if df_hist.empty:
                out_items.append(ForecastPerBirim(
                    birim_id=int(bid),
                    birim_adi=birim_display_name,
                    note="Seçilen birim için tarihsel veri bulunamadı",
                ))
                continue

            # years_ahead'i hedef yıla göre türet (varsa)
            if target_year is not None:
                last_year = int(df_hist["Yil"].max())
                delta = int(target_year) - last_year
                if delta < 1:
                    out_items.append(ForecastPerBirim(
                        birim_id=int(bid),
                        birim_adi=birim_display_name,
                        note=f"target_year {target_year} son tarihsel yıl {last_year}’dan büyük olmalı",
                    ))
                    continue
                _years_ahead = min(delta, 10)
            else:
                _years_ahead = max(1, min(int(years_ahead), 10))  # type: ignore[arg-type]

            prophet_model = None
            prophet_note: Optional[str] = None
            prophet_list: Optional[List[ForecastPoint]] = None
            if HAS_PROPHET:
                try:
                    out_p = forecast_years(df_hist, years_ahead=_years_ahead, model="prophet")
                    prophet_model = str(out_p["model"])
                    rows_p = out_p["forecast_df"][ ["Yil","YayinSayisi"] ].itertuples(index=False, name=None)
                    prophet_list = [ForecastPoint(yil=int(y), deger=float(v)) for (y, v) in rows_p]
                    prophet_note = str(out_p.get("note", "Her şey yolunda"))
                except Exception as e:
                    prophet_list = []
                    prophet_note = f"Prophet hata: {e}"
            else:
                prophet_note = "Prophet kurulu değil"

            # Linear
            try:
                out_l = forecast_years(df_hist, years_ahead=_years_ahead, model="linear")
                linear_model = str(out_l["model"])
                rows_l = out_l["forecast_df"][ ["Yil","YayinSayisi"] ].itertuples(index=False, name=None)
                linear_list = [ForecastPoint(yil=int(y), deger=float(v)) for (y, v) in rows_l]
            except Exception as e:
                out_items.append(ForecastPerBirim(
                    birim_id=int(bid),
                    birim_adi=birim_display_name,
                    note=f"Linear forecast error: {e}",
                    prophet_model=prophet_model,
                    prophet_forecast=prophet_list,
                    prophet_note=prophet_note,
                ))
                continue

            # Sadece belirli bir yıl istendiyse listeleri filtrele
            if target_year is not None:
                ty = int(target_year)
                if prophet_list is not None:
                    prophet_list = [p for p in prophet_list if getattr(p, 'yil', None) == ty]
                if linear_list is not None:
                    linear_list = [p for p in linear_list if getattr(p, 'yil', None) == ty]

            general_note = str(out_l.get("note", "Her şey yolunda"))
            out_items.append(ForecastPerBirim(
                birim_id=int(bid),
                birim_adi=birim_display_name,
                prophet_model=prophet_model,
                prophet_forecast=prophet_list,
                prophet_note=prophet_note,
                linear_model=linear_model,
                linear_forecast=linear_list,
                note=general_note,
            ))

        except Exception as e:
            out_items.append(ForecastPerBirim(
                birim_id=int(bid),
                birim_adi=birim_display_name,
                note=f"Hata: {e}",
            ))

    if not out_items:
        raise HTTPException(status_code=404, detail="Veri bulunamadı")

    return ForecastMultiResponse(forecasts=out_items)

