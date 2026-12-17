import asyncio
import logging
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from time import monotonic
from uuid import uuid4

import av
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse, Response
from sqlalchemy import JSON, Column, ForeignKey, String, create_engine, delete, select, update
from sqlalchemy.orm import Session, declarative_base

import ml_engine

Base = declarative_base()
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///sentinel.db"))


class Analysis(Base):
    __tablename__ = "analyses"
    id = Column(String, primary_key=True)
    name = Column(String)
    created = Column(String)
    status = Column(String)
    info = Column(JSON)


class AnalysisResult(Base):
    __tablename__ = "results"
    id = Column(String, ForeignKey("analyses.id"), primary_key=True)
    data = Column(JSON)


class AnalysisWarning(Base):
    __tablename__ = "warnings"
    id = Column(String, ForeignKey("analyses.id"), primary_key=True)
    messages = Column(JSON)


class LiveSession(Base):
    __tablename__ = "live"
    id = Column(String, primary_key=True)
    state = Column(String)


pool = ThreadPoolExecutor(1)
# A long file upload must not monopolize the live segment queue.
live_pool = ThreadPoolExecutor(1)
jobs = {}
processing_previews = {}
LIMIT = 256 * 1024 * 1024
P = "/api/v1"


@asynccontextmanager
async def lifespan(app):
    Base.metadata.create_all(engine)
    with Session(engine) as db:
        db.execute(
            update(Analysis)
            .where(Analysis.status.in_(["queued", "running"]))
            .values(status="interrupted")
        )
        db.commit()
    yield
    for task in list(jobs.values()):
        task.cancel()
    await asyncio.gather(*jobs.values(), return_exceptions=True)


app = FastAPI(lifespan=lifespan, title="AI Sentinel")


@app.get(P + "/health")
def health():
    with Session(engine) as db:
        db.execute(select(1))
    return {"status": "ok", "pending": len(jobs)}


@app.get(P + "/models/status")
def models():
    return ml_engine.status()


def inspect(path):
    try:
        with av.open(
            str(path),
            options={
                "protocol_whitelist": "file",
                "format_whitelist": "wav,mp3,mov,matroska,webm,flac,ogg,aac",
            },
        ) as c:
            kinds = [k for k in ("audio", "video") if getattr(c.streams, k)]
            if not kinds:
                raise ValueError()
            duration = c.duration / av.time_base if c.duration else None
            if duration and duration > 600:
                raise HTTPException(413, "Длительность более 600 с")
            for k in kinds:
                stream = getattr(c.streams, k)[0]
                if k == "video" and stream.width * stream.height > 8294400:
                    raise ValueError()
            return dict(kinds=kinds, duration=duration)
    except (ValueError, OSError, EOFError) as e:
        raise HTTPException(422, "Повреждённый или неподдерживаемый файл") from e


def fetch(db, id):
    a = db.get(Analysis, id)
    if not a:
        raise HTTPException(404, "Проверка не найдена")
    return a


async def run(id, path, kinds):
    start = monotonic()
    future = None
    try:
        with Session(engine) as db:
            fetch(db, id).status = "running"
            db.commit()
        if "video" in kinds:
            preview = processing_previews[id] = {}
            future = pool.submit(
                ml_engine.analyze, path, kinds, on_frame=lambda frame: preview.update(frame=frame)
            )
        else:
            future = pool.submit(ml_engine.analyze, path, kinds)
        try:
            result = await asyncio.wait_for(asyncio.wrap_future(future), 900)
        except asyncio.TimeoutError:
            result = dict(status="timeout", warnings=["Timeout"])
        except Exception:
            logging.exception("Worker failed")
            result = dict(status="failed", warnings=["Worker error"])
        result["processing_s"] = round(monotonic() - start, 3)
        with Session(engine) as db:
            a = db.get(Analysis, id)
            if a:
                a.status = result["status"]
                db.add(AnalysisResult(id=id, data=result))
                db.add(AnalysisWarning(id=id, messages=result["warnings"]))
                db.commit()
    finally:
        processing_previews.pop(id, None)
        if future:
            future.add_done_callback(lambda _: path.unlink(missing_ok=True))
        else:
            path.unlink(missing_ok=True)


@app.post(P + "/analyses", status_code=202)
async def upload(request: Request, name: str):
    if len(name) > 200 or Path(name).suffix.lower() not in {
        ".wav",
        ".mp3",
        ".flac",
        ".ogg",
        ".aac",
        ".m4a",
        ".mp4",
        ".mov",
        ".mkv",
        ".webm",
    }:
        raise HTTPException(415, "Формат файла")
    if len(jobs) >= 8:
        raise HTTPException(429, "Очередь заполнена")
    id = uuid4().hex
    with tempfile.NamedTemporaryFile(delete=False) as f:
        path = Path(f.name)
    try:
        with path.open("wb") as f:
            async with asyncio_timeout(120):
                async for data in request.stream():
                    if f.tell() + len(data) > LIMIT:
                        raise HTTPException(413, "Слишком большой файл")
                    f.write(data)
        info = await asyncio.to_thread(inspect, path)
        if len(jobs) >= 8:
            raise HTTPException(429, "Очередь заполнена")
        with Session(engine) as db:
            db.add(
                Analysis(
                    id=id,
                    name=name,
                    created=datetime.now(timezone.utc).isoformat(),
                    status="queued",
                    info=info,
                )
            )
            db.commit()
        task = jobs[id] = asyncio.create_task(run(id, path, info["kinds"]))
        task.add_done_callback(lambda t: jobs.pop(id, None))
        return {"id": id}
    except BaseException:
        path.unlink(missing_ok=True)
        raise


@asynccontextmanager
async def asyncio_timeout(seconds):
    import anyio

    try:
        with anyio.fail_after(seconds):
            yield
    except TimeoutError as e:
        raise HTTPException(408, "Время загрузки истекло") from e


@app.get(P + "/analyses")
def history():
    with Session(engine) as db:
        return list(db.scalars(select(Analysis).order_by(Analysis.created.desc())))


@app.get(P + "/analyses/{id}")
def details(id: str):
    with Session(engine) as db:
        return fetch(db, id)


@app.get(P + "/analyses/{id}/preview")
async def processing_preview(id: str):
    return JSONResponse(
        processing_previews.get(id, {}).get("frame"), headers={"Cache-Control": "no-store"}
    )


@app.get(P + "/analyses/{id}/result")
def result(id: str):
    with Session(engine) as db:
        fetch(db, id)
        row = db.get(AnalysisResult, id)
        if not row:
            raise HTTPException(409, "Результат недоступен")
        return row.data


@app.get(P + "/analyses/{id}/report")
def report(id: str, format: str = "json"):
    from .pdf import render

    row = details(id)
    data = result(id)
    if format == "pdf":
        return Response(
            render(row, data),
            media_type="application/pdf",
            headers={"Content-Disposition": "attachment; filename=sentinel.pdf"},
        )
    if format != "json":
        raise HTTPException(422, "format")
    data = dict(data, name=row.name, created=row.created, info=row.info, id=id)
    return JSONResponse(data, headers={"Content-Disposition": "attachment; filename=sentinel.json"})


@app.delete(P + "/analyses/{id}", status_code=204)
async def remove(id: str):
    with Session(engine) as db:
        a = fetch(db, id)
        if id in jobs:
            jobs[id].cancel()
        for cls in (AnalysisWarning, AnalysisResult):
            db.execute(delete(cls).where(cls.id == id))
        db.delete(a)
        db.commit()


def confirm_live_speech(output, offset, previous_tts):
    """Only raise a live speech alert for adjacent positive segments."""
    audio = output.get("audio", {})
    if audio.get("label") != "TTS":
        return None
    if previous_tts is None or offset - previous_tts > 5:
        audio["label"] = "UNKNOWN"
        report = audio["report"]
        report["label"] = "UNKNOWN"
        report["conclusion_ru"] = (
            "Есть признаки синтеза в одном фрагменте. "
            "Для предупреждения требуется повторное срабатывание в следующем фрагменте."
        )
    return offset


@app.websocket(P + "/live/{session_id}")
async def live(ws: WebSocket, session_id: str):
    import math
    from urllib.parse import urlparse

    origin = ws.headers.get("origin")
    if origin and urlparse(origin).netloc != ws.headers.get("host"):
        await ws.close(code=1008)
        return
    await ws.accept()
    sid = uuid4().hex
    with Session(engine) as db:
        db.add(LiveSession(id=sid, state="active"))
        db.commit()
    try:
        last = -1
        previous_tts = None
        while True:
            meta = await asyncio.wait_for(ws.receive_json(), 300)
            offset = float(meta["offset"])
            if not math.isfinite(offset) or offset < 0 or offset <= last:
                raise ValueError()
            last = offset
            data = await asyncio.wait_for(ws.receive_bytes(), 15)
            if not data or len(data) > 16 * 1024 * 1024:
                raise ValueError()
            with tempfile.NamedTemporaryFile(delete=False) as f:
                path = Path(f.name)
                f.write(data)
            try:
                info = await asyncio.to_thread(inspect, path)
                if (info["duration"] or 0) > 12:
                    raise ValueError()

                def work(source, tracks):
                    try:
                        return ml_engine.analyze(source, tracks, with_visuals=False)
                    finally:
                        source.unlink(missing_ok=True)

                future = live_pool.submit(work, path, info["kinds"])
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            output = await asyncio.wait_for(asyncio.shield(asyncio.wrap_future(future)), 120)
            previous_tts = confirm_live_speech(output, offset, previous_tts)
            await ws.send_json(dict(output, offset=offset))
    except WebSocketDisconnect:
        pass
    except (ValueError, TypeError, KeyError, HTTPException, asyncio.TimeoutError):
        await ws.send_json({"error": "Некорректный фрагмент или таймаут"})
        await ws.close(code=1008)
    finally:
        with Session(engine) as db:
            db.execute(delete(LiveSession).where(LiveSession.id == sid))
            db.commit()


@app.websocket(P + "/live-preview/{session_id}")
async def live_preview(ws: WebSocket, session_id: str):
    from urllib.parse import urlparse

    from ml_engine.live_preview import LivePreview

    origin = ws.headers.get("origin")
    if origin and urlparse(origin).netloc != ws.headers.get("host"):
        await ws.close(code=1008)
        return
    await ws.accept()
    try:
        preview = await asyncio.to_thread(LivePreview)
        while True:
            data = await ws.receive_bytes()
            if not data or len(data) > 512 * 1024:
                await ws.close(code=1009)
                return
            result = await asyncio.to_thread(preview.render, data)
            await ws.send_json(result)
    except WebSocketDisconnect:
        pass
    except Exception:
        logging.exception("Screen preview failed")
        await ws.close(code=1011)
