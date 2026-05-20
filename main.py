import base64
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse

from stone_counter import count_stones, load_model

BASE_DIR = Path(__file__).parent
INDEX_HTML = BASE_DIR / "templates" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_model()
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))


@app.post("/count")
async def count(file: UploadFile = File(...)) -> JSONResponse:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="画像ファイルをアップロードしてください")
    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="空のファイルです")

    count_value, annotated_png = count_stones(image_bytes)
    return JSONResponse(
        {
            "count": count_value,
            "image_b64": base64.b64encode(annotated_png).decode(),
        }
    )
