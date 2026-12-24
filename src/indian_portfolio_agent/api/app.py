"""
HTTP API for the portfolio app.

Run locally:  python -m indian_portfolio_agent.cli.serve
OpenAPI spec: /openapi.json (the frontend's TypeScript types are generated from it).

There is no authentication: the server binds to localhost and serves one user.
``current_user_id`` is the single seam to replace when this becomes multi-user.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from indian_portfolio_agent.api import schemas
from indian_portfolio_agent.db.models import (
    DEFAULT_USER_ID,
    Holding,
    HoldingNote,
    HoldingSleeve,
    Security,
    Snapshot,
)
from indian_portfolio_agent.db.session import _default_sessionmaker, get_session
from indian_portfolio_agent.portfolio import (
    diagnostic_service,
    pms_service,
    rebalance_service,
    service,
    stock_service,
)
from indian_portfolio_agent.portfolio.snapshot_store import (
    SnapshotStore,
    build_bundle_from_local_state,
    load_bundle_from_file,
)
from indian_portfolio_agent.portfolio.parser import StatementError, parse_groww_holdings
from indian_portfolio_agent.portfolio.sectors import ensure_securities
from indian_portfolio_agent.store.paths import get_paths
from indian_portfolio_agent.store.sector_map import UNMAPPED_SECTOR, all_canonical_sectors

MAX_UPLOAD_BYTES = 5 * 1024 * 1024
_XLSX_MAGIC = b"PK\x03\x04"  # .xlsx is a zip archive

app = FastAPI(title="Indian Portfolio Agent")


def current_user_id() -> str:
    return DEFAULT_USER_ID


def data_dir() -> Path:
    """Where grounded YAML/CSV stores live. Seam so tests can inject tmp_path."""
    return get_paths().data_dir


def outputs_dir() -> Path:
    """Where policy-analysis reports (RUN-*.json) live. A seam so tests can point elsewhere."""
    return get_paths().outputs_dir


_SNAPSHOT_STORES: dict[tuple[str, str], SnapshotStore] = {}


def get_snapshot_store() -> SnapshotStore:
    """Lazy per-storage-dir SnapshotStore for stateless <200ms diagnostics."""
    paths = get_paths()
    key = (str(paths.data_dir), str(paths.outputs_dir))
    store = _SNAPSHOT_STORES.get(key)
    if store is None:
        def _load() -> object:
            snap_file = paths.data_dir / "snapshots" / "latest.json"
            if snap_file.is_file():
                return load_bundle_from_file(snap_file)
            with _default_sessionmaker()() as s:
                return build_bundle_from_local_state(
                    s, data_dir=paths.data_dir, outputs_dir=paths.outputs_dir
                )

        store = SnapshotStore(loader=_load)
        _SNAPSHOT_STORES[key] = store
    return store


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/holdings/upload", response_model=schemas.UploadResult)
def upload_holdings(
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
    user_id: str = Depends(current_user_id),
) -> schemas.UploadResult:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 5 MB.")
    if not data.startswith(_XLSX_MAGIC):
        raise HTTPException(422, "Please upload the .xlsx holdings statement from Groww.")

    digest = hashlib.sha256(data).hexdigest()
    existing = session.scalar(
        select(Snapshot).where(Snapshot.user_id == user_id, Snapshot.file_sha256 == digest)
    )
    if existing:
        return schemas.UploadResult(snapshot=service.snapshot_out(session, existing), duplicate=True)

    try:
        parsed = parse_groww_holdings(data)
    except StatementError as exc:
        raise HTTPException(422, str(exc)) from exc

    unmapped = ensure_securities(session, [(h.isin, h.name) for h in parsed.holdings])
    snap = Snapshot(user_id=user_id, file_sha256=digest, as_of_date=parsed.as_of_date)
    snap.holdings = [Holding(user_id=user_id, **vars(h)) for h in parsed.holdings]
    session.add(snap)
    try:
        session.commit()
    except IntegrityError:  # two identical uploads racing: the unique constraint decides
        session.rollback()
        existing = session.scalar(
            select(Snapshot).where(Snapshot.user_id == user_id, Snapshot.file_sha256 == digest)
        )
        if existing is None:
            raise
        return schemas.UploadResult(snapshot=service.snapshot_out(session, existing), duplicate=True)

    return schemas.UploadResult(
        snapshot=service.snapshot_out(session, snap), duplicate=False,
        warnings=parsed.warnings, unmapped_isins=unmapped,
    )


@app.get("/api/snapshots", response_model=list[schemas.SnapshotOut])
def snapshots(
    session: Session = Depends(get_session), user_id: str = Depends(current_user_id)
) -> list[schemas.SnapshotOut]:
    return [service.snapshot_out(session, s) for s in service.list_snapshots(session, user_id)]


@app.get("/api/portfolio", response_model=schemas.PortfolioOut | None)
def portfolio(
    snapshot_id: int | None = None,
    session: Session = Depends(get_session),
    user_id: str = Depends(current_user_id),
) -> schemas.PortfolioOut | None:
    """The chosen snapshot (default: newest). ``null`` before anything is uploaded."""
    result = service.get_portfolio(session, user_id, snapshot_id)
    if result is None and snapshot_id is not None:
        raise HTTPException(404, "Snapshot not found.")
    return result


@app.put("/api/holdings/{isin}/note", response_model=schemas.NoteIn)
def put_note(
    isin: str, body: schemas.NoteIn,
    session: Session = Depends(get_session), user_id: str = Depends(current_user_id),
) -> schemas.NoteIn:
    isin = isin.upper()
    # Only notes on stocks the user actually holds or held.
    known = session.scalar(select(Holding.id).where(Holding.user_id == user_id, Holding.isin == isin).limit(1))
    if known is None:
        raise HTTPException(404, "No such holding.")
    row = session.get(HoldingNote, (user_id, isin))
    if body.note.strip() == "":
        if row:
            session.delete(row)
    elif row:
        row.note = body.note
    else:
        session.add(HoldingNote(user_id=user_id, isin=isin, note=body.note))
    session.commit()
    return body


@app.put("/api/holdings/{isin}/sleeve", response_model=schemas.SleeveIn)
def put_sleeve(
    isin: str, body: schemas.SleeveIn,
    session: Session = Depends(get_session), user_id: str = Depends(current_user_id),
) -> schemas.SleeveIn:
    """Choose a stock's sleeve by hand; ``auto`` goes back to the derived one."""
    isin = isin.upper()
    known = session.scalar(select(Holding.id).where(Holding.user_id == user_id, Holding.isin == isin).limit(1))
    if known is None:
        raise HTTPException(404, "No such holding.")
    row = session.get(HoldingSleeve, (user_id, isin))
    if body.sleeve == "auto":
        if row:
            session.delete(row)
    elif row:
        row.sleeve = body.sleeve
    else:
        session.add(HoldingSleeve(user_id=user_id, isin=isin, sleeve=body.sleeve))
    session.commit()
    return body


@app.post("/api/rebalance", response_model=schemas.RebalanceOut | None)
def rebalance(
    body: schemas.RebalanceIn,
    snapshot_id: int | None = None,
    session: Session = Depends(get_session),
    user_id: str = Depends(current_user_id),
    reports_dir: Path = Depends(outputs_dir),
) -> schemas.RebalanceOut | None:
    """Sleeve drift, position caps and concentration for a snapshot (default: newest).

    A POST because the answer depends on a body (risk band, assets held elsewhere), but
    it changes nothing. ``null`` before anything is uploaded.
    """
    try:
        result = rebalance_service.get_rebalance(
            session, user_id, body.risk_band, dict(body.external_values), snapshot_id, reports_dir
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if result is None and snapshot_id is not None:
        raise HTTPException(404, "Snapshot not found.")
    return result


@app.get("/api/sectors", response_model=schemas.SectorsOut)
def sectors() -> schemas.SectorsOut:
    return schemas.SectorsOut(sectors=[*all_canonical_sectors(), UNMAPPED_SECTOR])


@app.put("/api/securities/{isin}/sector", response_model=schemas.SectorIn)
def override_sector(
    isin: str, body: schemas.SectorIn, session: Session = Depends(get_session)
) -> schemas.SectorIn:
    if body.sector not in {*all_canonical_sectors(), UNMAPPED_SECTOR}:
        raise HTTPException(422, "Unknown sector.")
    sec = session.get(Security, isin.upper())
    if sec is None:
        raise HTTPException(404, "Unknown security.")
    sec.canonical_sector = body.sector
    sec.sector_source = "manual"
    session.commit()
    return body


@app.get("/api/profile", response_model=schemas.ProfileOut)
def get_profile(
    session: Session = Depends(get_session),
    user_id: str = Depends(current_user_id),
) -> schemas.ProfileOut:
    return pms_service.get_profile(session, user_id)


@app.put("/api/profile", response_model=schemas.ProfileOut)
def put_profile(
    body: schemas.ProfileIn,
    session: Session = Depends(get_session),
    user_id: str = Depends(current_user_id),
) -> schemas.ProfileOut:
    return pms_service.save_profile(session, user_id, body)


@app.get("/api/watchlist", response_model=list[schemas.WatchlistOut])
def get_watchlist(
    session: Session = Depends(get_session),
    user_id: str = Depends(current_user_id),
) -> list[schemas.WatchlistOut]:
    return pms_service.list_watchlist(session, user_id)


@app.post("/api/watchlist", response_model=schemas.WatchlistOut)
def add_watchlist_item(
    body: schemas.WatchlistIn,
    session: Session = Depends(get_session),
    user_id: str = Depends(current_user_id),
) -> schemas.WatchlistOut:
    return pms_service.upsert_watchlist_item(session, user_id, body)


@app.delete("/api/watchlist/{isin}")
def remove_watchlist_item(
    isin: str,
    session: Session = Depends(get_session),
    user_id: str = Depends(current_user_id),
) -> dict[str, bool]:
    if not pms_service.delete_watchlist_item(session, user_id, isin):
        raise HTTPException(404, "Watchlist item not found.")
    return {"deleted": True}


@app.get("/api/macro", response_model=schemas.GlobalMacroOut)
def get_macro(session: Session = Depends(get_session)) -> schemas.GlobalMacroOut:
    return pms_service.get_macro_view(session, allow_web=False)


@app.post("/api/macro/refresh", response_model=schemas.GlobalMacroOut)
def refresh_macro(
    allow_web: bool = True,
    session: Session = Depends(get_session),
) -> schemas.GlobalMacroOut:
    out = pms_service.get_macro_view(session, allow_web=allow_web, force_refresh=True)
    session.commit()
    return out


@app.get("/api/portfolio/alignment", response_model=schemas.PortfolioAnalysisOut | None)
def get_growth_alignment(
    snapshot_id: int | None = None,
    session: Session = Depends(get_session),
    user_id: str = Depends(current_user_id),
    reports_dir: Path = Depends(outputs_dir),
) -> schemas.PortfolioAnalysisOut | None:
    out = pms_service.get_growth_alignment(session, user_id, reports_dir, snapshot_id=snapshot_id)
    if out is None and snapshot_id is not None:
        raise HTTPException(404, "Snapshot not found.")
    return out


@app.post("/api/analyse-portfolio", response_model=schemas.PortfolioAnalysisOut | None)
def analyse_portfolio_endpoint(
    body: schemas.AnalysePortfolioIn,
    snapshot_id: int | None = None,
    session: Session = Depends(get_session),
    user_id: str = Depends(current_user_id),
    reports_dir: Path = Depends(outputs_dir),
) -> schemas.PortfolioAnalysisOut | None:
    try:
        out = pms_service.analyse_portfolio(
            session, user_id, reports_dir, body, snapshot_id=snapshot_id
        )
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    if out is None and snapshot_id is not None:
        raise HTTPException(404, "Snapshot not found.")
    return out


@app.post("/api/grounding/company-metrics", response_model=schemas.GroundingImportResult)
def upload_company_metrics(
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
) -> schemas.GroundingImportResult:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 5 MB.")
    try:
        return pms_service.import_company_metrics(session, data, file.filename or "")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/api/grounding/macro-indicators", response_model=schemas.GroundingImportResult)
def upload_macro_indicators(
    file: UploadFile = File(...),
    session: Session = Depends(get_session),
) -> schemas.GroundingImportResult:
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 5 MB.")
    try:
        return pms_service.import_macro_indicators(session, data, file.filename or "")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/v1/snapshot/status", response_model=schemas.SnapshotStatusOut)
def snapshot_status(
    store: SnapshotStore = Depends(get_snapshot_store),
) -> schemas.SnapshotStatusOut:
    bundle = store.get_bundle()
    return schemas.SnapshotStatusOut(
        snapshot_version=bundle.snapshot_version,
        ruleset_version=bundle.ruleset_version,
        macro_as_of_date=bundle.macro_assessment.as_of_date,
        companies_count=len(bundle.company_views),
        sectors_count=len(bundle.sector_views),
        quarantined_isins=sorted(bundle.quarantined_isins),
    )


@app.post("/v1/diagnose", response_model=schemas.DiagnoseResponse)
def diagnose_portfolio_stateless(
    body: schemas.DiagnoseRequest,
    store: SnapshotStore = Depends(get_snapshot_store),
) -> schemas.DiagnoseResponse:
    """Stateless, zero-PII <200ms portfolio diagnostic endpoint (Phase 0 B2B API)."""
    bundle = store.get_bundle()
    return diagnostic_service.diagnose_portfolio(bundle, body)


@app.get("/v1/stock/{query}", response_model=schemas.SingleStockDossierOut)
def get_single_stock_dossier(
    query: str,
    store: SnapshotStore = Depends(get_snapshot_store),
) -> schemas.SingleStockDossierOut:
    """Stateless <50ms Quant+Qual+Macro dossier for a stock (ISIN, NSE symbol, or name)."""
    bundle = store.get_bundle()
    dossier = stock_service.diagnose_single_stock(bundle, query)
    if dossier is None:
        raise HTTPException(404, f"Unknown stock / ISIN: {query}")
    return schemas.SingleStockDossierOut(**dossier)


@app.post("/v1/stock/{query}/verify", response_model=schemas.SingleStockDossierOut)
def verify_single_stock_endpoint(
    query: str,
    body: schemas.SingleStockVerifyIn | None = None,
    session: Session = Depends(get_session),
    store: SnapshotStore = Depends(get_snapshot_store),
    d_dir: Path = Depends(data_dir),
    reports_dir: Path = Depends(outputs_dir),
) -> schemas.SingleStockDossierOut:
    """Explicit Plane A qualitative verification + quant merge for one stock."""
    force = True if body is None else body.force_refresh
    dossier, updated_bundle = stock_service.verify_single_stock(
        session,
        query,
        data_dir=d_dir,
        outputs_dir=reports_dir,
        force_refresh=force,
    )
    if dossier is None:
        raise HTTPException(404, f"Unknown stock / ISIN: {query}")
    store.set_bundle(updated_bundle)
    return schemas.SingleStockDossierOut(**dossier)
