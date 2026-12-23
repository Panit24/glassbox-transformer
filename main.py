import base64
import io
import httpx
from fastapi import FastAPI, UploadFile, Form, HTTPException
from PIL import Image, ImageOps
from pydantic import BaseModel, Field
from tiny import generate

app = FastAPI(title="Inside AI", description="Try /inspect first. Only /chat needs Ollama.")


class Experiment(BaseModel):
    prompt: str = Field(default="the capital of thailand is", max_length=2000)
    steps: int = Field(default=3, ge=1, le=12)
    trained: bool = True


@app.post("/inspect")
def inspect(body: Experiment):
    """Trace a tiny word model, one generated token at a time."""
    try:
        return generate(body.prompt, body.steps, body.trained)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


def prepare(photo):
    data = photo.file.read(5 * 1024 * 1024 + 1)
    if len(data) > 5 * 1024 * 1024:
        raise HTTPException(413, "Photo exceeds 5 MiB.")
    try:
        with Image.open(io.BytesIO(data), formats=["JPEG", "PNG", "WEBP"]) as im:
            if im.width * im.height > 16000000:
                raise HTTPException(413, "Photo exceeds 16 megapixels.")
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            rgb.thumbnail((1280, 1280))
            buf = io.BytesIO()
            rgb.save(buf, "JPEG", quality=90)
            return base64.b64encode(buf.getvalue()).decode(), rgb.size
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "Use a valid JPEG, PNG or WebP.") from exc


@app.post("/chat")
def chat(prompt: str = Form("", max_length=8000),
         code: str = Form("", max_length=30000), photo: UploadFile | None = None):
    """Send one turn to local Ollama. Pasted code is never executed."""
    if not (prompt.strip() or code.strip() or photo):
        raise HTTPException(422, "Provide a prompt, code or photo.")
    content = prompt.strip() or ("Explain this code." if code.strip() else "Describe this photo.")
    if code.strip():
        content += "\n\nSource code:\n" + code
    message = {"role": "user", "content": content}
    size = None
    if photo:
        encoded, size = prepare(photo)
        message["images"] = [encoded]
    payload = dict(model="gemma3:4b", messages=[message], stream=False,
                   options={"num_predict": 512})
    try:
        response = httpx.post("http://127.0.0.1:11434/api/chat", json=payload,
                              timeout=180, trust_env=False)
        response.raise_for_status()
        data = response.json()
        return dict(answer=data["message"]["content"], model=payload["model"],
                    image_size=size, input_tokens=data.get("prompt_eval_count"),
                    output_tokens=data.get("eval_count"))
    except httpx.TimeoutException as exc:
        raise HTTPException(504, "Ollama timed out.") from exc
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(502, "Check Ollama and run ollama pull gemma3:4b.") from exc
