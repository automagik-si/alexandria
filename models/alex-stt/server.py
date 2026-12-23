import asyncio
from contextlib import asynccontextmanager
import hmac
import logging
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import time
import wave

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
import torch
from transformers import AutoModel

ROOT = Path(os.environ.get('ALEX_STT_ROOT', '/opt/alex-stt'))
KEY_FILE = Path(os.environ.get('ALEX_STT_KEY_FILE', ROOT / 'api.key'))
DEVICE = os.environ.get('ALEX_STT_DEVICE', 'cuda:0')
THREADS = int(os.environ.get('ALEX_STT_THREADS', '6'))
CPU_BF16 = os.environ.get('ALEX_STT_CPU_BF16', '0') == '1'
MODEL = 'alex-stt'
REPO = 'ai-sage/GigaAM-Multilingual-v2'
REVISION = 'c9d7aee4afe99fcc50064ac3ebab35d7db6fbc36'
RATE = 16000
MAX_FILE = 25 * 1024 * 1024
MAX_BODY = MAX_FILE + 64 * 1024
FORMATS = {'json', 'verbose_json', 'text', 'srt', 'vtt'}
LOG = logging.getLogger('uvicorn.error')
GPU_LOCK = threading.Lock()


class UploadLimit(MultiPartException):
    pass


class TranscriptionForm(MultiPartParser):
    file_size = 0

    def on_part_data(self, data: bytes, start: int, end: int) -> None:
        if self._current_part.file is not None:
            self.file_size += end - start
            if self.file_size > MAX_FILE:
                raise UploadLimit('Audio upload exceeds 25 MiB')
        super().on_part_data(data, start, end)

    async def parse(self):
        try:
            return await super().parse()
        except BaseException:
            for file in self._files_to_close_on_error:
                file.close()
            raise


async def bounded_body(request):
    received = 0
    async for part in request.stream():
        received += len(part)
        if received > MAX_BODY:
            raise UploadLimit('Multipart request exceeds the upload limit')
        yield part


def prepare_cpu(model):
    torch.set_num_threads(THREADS)
    model.float()
    model.model.cfg.encoder_autocast_dtype = 'float32'
    if CPU_BF16:
        # The model only autocasts on CUDA, so wrap the encoder for CPUs with AVX512-BF16.
        encoder = model.model.encoder
        forward = encoder.forward

        def autocast_forward(*args, **kwargs):
            with torch.autocast('cpu', dtype=torch.bfloat16):
                encoded, lengths = forward(*args, **kwargs)
            return encoded.float(), lengths

        encoder.forward = autocast_forward
    LOG.info('model loaded revision=%s torch=%s device=cpu threads=%s bf16=%s',
             REVISION, torch.__version__, THREADS, CPU_BF16)
    return model


def load_model():
    model = AutoModel.from_pretrained(
        ROOT / f'snapshot-{REVISION}',
        revision="c9d7aee4afe99fcc50064ac3ebab35d7db6fbc36",
        trust_remote_code=True,
        local_files_only=True,
        use_safetensors=True,
        language='auto',
    ).eval()
    # Keep only the formatted output head used by this API.
    del model.model.heads['raw']
    if DEVICE == 'cpu':
        return prepare_cpu(model)
    model.model.encoder.to(dtype=torch.bfloat16)
    model.model.cfg.encoder_autocast_dtype = 'bfloat16'
    LOG.info('prepared CPU weights')
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_capability(0) != (12, 0):
        raise RuntimeError('Expected one visible Blackwell SM120 GPU')
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction((1750 * 1024**2) / total, 0)
    LOG.info('initialized CUDA and applied allocator limit')
    model.to('cuda:0')
    torch.cuda.synchronize(0)
    torch.cuda.empty_cache()
    LOG.info('model loaded revision=%s torch=%s cuda=%s', REVISION, torch.__version__, torch.version.cuda)
    return model


@asynccontextmanager
async def lifespan(app):
    app.state.key = KEY_FILE.read_bytes().strip()
    app.state.gate = asyncio.Semaphore(2)
    app.state.model = await asyncio.to_thread(load_model)
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)


def require_auth(request):
    expected = b'Bearer ' + request.app.state.key
    supplied = request.headers.get('authorization', '').encode('latin-1')
    if not hmac.compare_digest(supplied, expected):
        raise HTTPException(401, 'Invalid bearer credentials', headers={'WWW-Authenticate': 'Bearer'})


@app.get('/health')
async def health():
    return {'status': 'ok', 'model': MODEL, 'repo': REPO, 'revision': REVISION, 'device': DEVICE}


@app.get('/v1/models')
async def models(request: Request):
    require_auth(request)
    return {'object': 'list', 'data': [{'id': MODEL, 'object': 'model', 'created': 0, 'owned_by': 'alex'}]}


@torch.inference_mode()
def infer(model, path, language):
    # Keep the two preprocessing slots but serialize the model on its VRAM budget.
    with GPU_LOCK:
        return model.transcribe(str(path), language=language)['e2e'].text.strip()


def transcribe(model, uploaded, language):
    with tempfile.TemporaryDirectory(prefix='audio-', dir=ROOT) as directory:
        raw = Path(directory) / 'upload'
        decoded = Path(directory) / 'decoded.wav'
        raw.write_bytes(uploaded.read(MAX_FILE + 1))
        try:
            subprocess.run(
                ['ffmpeg', '-nostdin', '-y', '-i', str(raw), '-ac', '1', '-ar', str(RATE),
                 '-c:a', 'pcm_s16le', '-f', 'wav', str(decoded)],
                check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            with wave.open(str(decoded), 'rb') as audio:
                frames = audio.getnframes()
                if frames == 0:
                    raise HTTPException(400, 'Audio contains no samples')
                duration = frames / RATE
                if duration <= 25:
                    text = infer(model, decoded, language)
                    segments = [{'id': 0, 'start': 0.0, 'end': duration, 'text': text}]
                else:
                    segments = []
                    chunk = Path(directory) / 'chunk.wav'
                    for start in range(0, frames, 20 * RATE):
                        length = min(20 * RATE, frames - start)
                        with wave.open(str(chunk), 'wb') as part:
                            part.setparams((1, 2, RATE, 0, 'NONE', 'not compressed'))
                            part.writeframes(audio.readframes(length))
                        text = infer(model, chunk, language)
                        segments.append({'id': len(segments), 'start': start / RATE,
                                         'end': (start + length) / RATE, 'text': text})
        except (subprocess.SubprocessError, wave.Error, EOFError):
            raise HTTPException(400, 'Audio could not be decoded') from None
        return duration, segments


def timestamp(seconds, separator):
    milliseconds = round(1000 * seconds)
    minutes, remainder = divmod(milliseconds, 60_000)
    hours, minutes = divmod(minutes, 60)
    return f'{hours:02}:{minutes:02}:{remainder // 1000:02}{separator}{remainder % 1000:03}'


def format_response(response_format, duration, segments, language):
    text = ' '.join(segment['text'] for segment in segments if segment['text'])
    if response_format == 'json':
        return {'text': text}
    if response_format == 'verbose_json':
        return {'task': 'transcribe', 'language': language, 'duration': duration,
                'text': text, 'segments': segments}
    if response_format == 'text':
        return PlainTextResponse(text)
    vtt = response_format == 'vtt'
    separator = '.' if vtt else ','
    cues = [
        f"{segment['id'] + 1}\n{timestamp(segment['start'], separator)} --> "
        f"{timestamp(segment['end'], separator)}\n{segment['text']}"
        for segment in segments if segment['text']
    ]
    body = ('WEBVTT\n\n' if vtt else '') + '\n\n'.join(cues)
    return PlainTextResponse(body + '\n', media_type='text/vtt' if vtt else 'application/x-subrip')


@app.post('/v1/audio/transcriptions')
async def transcriptions(request: Request):
    require_auth(request)
    if request.headers.get('content-type', '').partition(';')[0].strip().lower() != 'multipart/form-data':
        raise HTTPException(400, 'Expected multipart/form-data')
    started = time.perf_counter()
    try:
        form = await TranscriptionForm(request.headers, bounded_body(request), max_files=1,
                                       max_fields=5, max_part_size=8192).parse()
    except UploadLimit as err:
        raise HTTPException(413, err.message) from None
    except (MultiPartException, ValueError):
        raise HTTPException(400, 'Invalid multipart form') from None

    try:
        uploaded = form.get('file')
        if not isinstance(uploaded, UploadFile) or not uploaded.size:
            raise HTTPException(400, 'An audio file is required')
        if form.get('model') not in (MODEL, f'openai/{MODEL}'):
            raise HTTPException(400, 'Unknown model')
        response_format = form.get('response_format', 'json')
        if not isinstance(response_format, str) or response_format not in FORMATS:
            raise HTTPException(400, 'Unsupported response format')
        language = form.get('language', 'auto')
        if not isinstance(language, str):
            raise HTTPException(400, 'Invalid language')
        language = language.lower().replace('_', '-').split('-', 1)[0] or 'auto'
        async with request.app.state.gate:
            job = asyncio.create_task(asyncio.to_thread(transcribe, request.app.state.model,
                                                        uploaded.file, language))
            try:
                duration, segments = await asyncio.shield(job)
            except asyncio.CancelledError:
                await asyncio.gather(job, return_exceptions=True)
                raise
            except HTTPException:
                raise
            except ValueError:
                raise HTTPException(400, 'Unsupported language or audio') from None
            except torch.OutOfMemoryError:
                LOG.error('transcription exceeded the CUDA allocator budget')
                raise HTTPException(503, 'Inference capacity exceeded') from None
            except Exception as err:
                LOG.error('transcription failed: %s', type(err).__name__)
                raise HTTPException(500, 'Transcription failed') from None
        LOG.info('transcribed file_bytes=%s duration_s=%.3f elapsed_s=%.3f format=%s',
                 uploaded.size, duration, time.perf_counter() - started, response_format)
        return format_response(response_format, duration, segments, language)
    finally:
        await form.close()
