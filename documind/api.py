"""FastAPI HTTP boundary. Run one worker per index directory."""
import logging
from contextlib import asynccontextmanager
from dataclasses import asdict

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from .config import Settings
from .models import ModelUnavailable
from .pdf import render_page
from .service import DocuMind
from .types import Answer, Document, Page, VerifiedClaim


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    document_ids: list[str] | None = Field(default=None, max_length=100)
    history: list[str] = Field(default_factory=list, max_length=5)
    compare: bool = False
    mode: str = Field(default="hybrid", pattern="^(hybrid|semantic)$")

    @field_validator("question")
    @classmethod
    def nonblank(cls, value):
        if len(value.strip()) < 3:
            raise ValueError("Enter a nonblank question")
        return value.strip()

    @field_validator("history")
    @classmethod
    def history_limit(cls, values):
        return [value[:500] for value in values]


class VerifyRequest(BaseModel):
    claim: str = Field(min_length=3, max_length=1000)
    document_ids: list[str] | None = Field(default=None, max_length=100)


def create_app(settings: Settings | None = None) -> FastAPI:
    selected = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        logging.basicConfig(level=getattr(logging, selected.log_level.upper(), logging.INFO),
                            format="%(asctime)s %(levelname)s %(name)s %(message)s")
        app.state.engine = DocuMind(selected)
        yield

    app = FastAPI(title="DocuMind API", version="1.3.0",
                  description="Local multi-document RAG with page citations and evidence checks.",
                  lifespan=lifespan)

    def engine(request: Request) -> DocuMind:
        return request.app.state.engine

    @app.exception_handler(ModelUnavailable)
    async def model_error(_request: Request, exc: ModelUnavailable):
        from fastapi.responses import JSONResponse
        return JSONResponse(status_code=503, content={"detail": str(exc)})

    @app.get("/health")
    def health(request: Request):
        store = engine(request)
        with store.lock:
            return {"status": "online", "profile": selected.profile,
                    "embedding_model": store.embedder.signature,
                    "llm": selected.ollama_model if selected.profile == "standard" else "extractive",
                    "documents": len(store.store.documents()), "chunks": len(store.store.chunks),
                    "note": "Model weights are loaded lazily; online is not a model readiness check."}

    @app.get("/documents", response_model=list[Document])
    def list_documents(request: Request):
        return [asdict(d) for d in engine(request).store.documents()]

    @app.post("/documents", status_code=201)
    async def upload_documents(request: Request, files: list[UploadFile] = File(...)):
        if not 1 <= len(files) <= selected.max_files_per_upload:
            raise HTTPException(422, "Too many files in one upload")
        results = []
        limit = selected.max_upload_mb * 1024 * 1024
        for file in files:
            try:
                data = await file.read(limit + 1)
                if len(data) > limit:
                    raise ValueError("PDF exceeds configured upload limit")
                doc, duplicate = await run_in_threadpool(engine(request).ingest, file.filename or "document.pdf", data)
                results.append({"name": file.filename, "status": "duplicate" if duplicate else "indexed",
                                "document": asdict(doc)})
            except ValueError as exc:
                results.append({"name": file.filename, "status": "error", "error": str(exc)})
            except ModelUnavailable as exc:
                results.append({"name": file.filename, "status": "error", "error": str(exc)})
            finally:
                await file.close()
        return {"results": results}

    @app.delete("/documents/{document_id}")
    def delete_document(document_id: str, request: Request):
        if not engine(request).delete(document_id):
            raise HTTPException(404, "Document not found")
        return {"deleted": document_id}

    @app.get("/documents/{document_id}/pages/{page}", response_model=Page)
    def get_page(document_id: str, page: int, request: Request):
        data = engine(request).store.page(document_id, page)
        if data is None:
            raise HTTPException(404, "Page not found")
        return asdict(data)

    @app.get("/documents/{document_id}/pages/{page}/image", response_class=Response)
    def get_page_image(document_id: str, page: int, request: Request,
                       quote: str = Query("", max_length=2000)):
        raw = engine(request).store.pdf(document_id)
        if raw is None:
            raise HTTPException(404, "Document not found")
        try:
            return Response(render_page(raw, page, quote), media_type="image/png",
                            headers={"Cache-Control": "no-store"})
        except ValueError as exc:
            raise HTTPException(404, str(exc)) from exc

    @app.post("/ask", response_model=Answer)
    def ask(body: AskRequest, request: Request):
        try:
            result = engine(request).ask(body.question, document_ids=body.document_ids,
                                         history=body.history, compare=body.compare, mode=body.mode)
            return asdict(result)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.post("/verify", response_model=VerifiedClaim)
    def verify(body: VerifyRequest, request: Request):
        try:
            return asdict(engine(request).verify_claim(body.claim, body.document_ids))
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return app


app = create_app()
