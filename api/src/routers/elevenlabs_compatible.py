"""ElevenLabs-compatible websocket TTS (multi-stream-input)."""

import asyncio
import base64
import json
from typing import Dict, Optional

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from loguru import logger

from ..services.speech_context import (
    MAX_CONTEXTS,
    SpeechContext,
    Words,
    check_websocket_access,
    parse_speed,
)
from ..structures.schemas import SpeechOptions
from .openai_compatible import (
    alias_rate,
    get_tts_service,
    process_and_validate_voices,
)

router = APIRouter(tags=["ElevenLabs Compatible TTS"])

FORMATS = {"pcm", "mp3"}
SAMPLE_RATES = {8000, 16000, 22050, 24000, 32000, 44100, 48000}
# Bit rates the mp3 encoder can produce, in kbps; ElevenLabs uses 32 to 192.
MP3_BIT_RATES = {32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320}


def _ascii_digits(value: str) -> bool:
    """Digits of the ASCII range only.

    str.isdigit() is true for characters int() cannot parse, such as the superscript
    digits, so it cannot guard an int() call.
    """
    return all(character in "0123456789" for character in value)


def parse_output_format(output_format: str) -> tuple[str, int, Optional[int]]:
    """Split an ElevenLabs output_format like pcm_24000 or mp3_44100_128.

    The trailing number of an mp3 format is its bit rate in kbps, so a caller
    that asks for mp3_44100_64 no longer silently gets 128 kbps.
    """
    parts = output_format.split("_")
    if len(parts) < 2 or parts[0] not in FORMATS or not _ascii_digits(parts[1]):
        raise ValueError(f"Unsupported output_format: {output_format}")
    rate = int(parts[1])
    if rate not in SAMPLE_RATES:
        raise ValueError(f"Unsupported sample rate: {rate}")
    if parts[0] != "mp3" or len(parts) < 3:
        return parts[0], rate, None
    if not _ascii_digits(parts[2]) or int(parts[2]) not in MP3_BIT_RATES:
        raise ValueError(f"Unsupported bit rate: {parts[2]}")
    return parts[0], rate, int(parts[2]) * 1000


def char_alignment(words: Words, duration: float, offset: float) -> dict:
    """Spread each word's timing evenly over its characters, in ms from offset.

    Each word is followed by a space lasting until the next word, the last one
    until the end of the audio, as clients advance their clock by each
    message's alignment span.
    """
    chars, starts, durations = [], [], []
    next_starts = [max(start, 0.0) for _, start, _ in words[1:]] + [duration]
    for (word, start, end), next_start in zip(words, next_starts):
        start = max(start, 0.0)
        step = max(end - start, 0) / len(word)
        for j, char in enumerate(word):
            chars.append(char)
            starts.append(round((offset + start + j * step) * 1000))
            durations.append(round(step * 1000))
        chars.append(" ")
        starts.append(round((offset + end) * 1000))
        durations.append(round(max(next_start - end, 0) * 1000))
    return {"chars": chars, "charStartTimesMs": starts, "charDurationsMs": durations}


@router.websocket(
    "/v1/text-to-speech/{voice_id}/multi-stream-input",
    dependencies=[Depends(check_websocket_access)],
)
async def multi_stream_input(
    websocket: WebSocket,
    voice_id: str,
    output_format: str = "mp3_44100_128",
    auto_mode: bool = False,
    sync_alignment: bool = False,
):
    await websocket.accept()
    try:
        audio_format, sample_rate, bit_rate = parse_output_format(output_format)
        tts_service = await get_tts_service()
    except ValueError as e:
        await websocket.close(code=1008, reason=str(e)[:120])
        return

    contexts: Dict[str, SpeechContext] = {}
    send_lock = asyncio.Lock()

    async def send(message: dict) -> None:
        async with send_lock:
            try:
                await websocket.send_text(json.dumps(message))
            except (WebSocketDisconnect, RuntimeError):
                pass

    async def open_context(context_id: str, message: dict) -> SpeechContext:
        voice_settings = message.get("voice_settings") or {}
        options = SpeechOptions.model_validate(message)
        aliases = options.voice_aliases
        voice = await process_and_validate_voices(voice_id, tts_service, aliases)
        speed = voice_settings.get("speed", 1.0)

        async def on_audio(
            data: bytes, words: Words, start: float, duration: float
        ) -> None:
            reply = {
                "audio": base64.b64encode(data).decode(),
                "isFinal": None,
                "contextId": context_id,
            }
            if words:
                reply["alignment"] = reply["normalizedAlignment"] = char_alignment(
                    words, duration, start if sync_alignment else 0.0
                )
            await send(reply)

        async def on_done() -> None:
            contexts.pop(context_id, None)
            await send({"isFinal": True, "contextId": context_id})

        async def on_error(error: str) -> None:
            logger.error(f"Websocket context {context_id} failed: {error}")
            await send({"error": error, "contextId": context_id})
            await on_done()

        return SpeechContext(
            tts_service,
            voice,
            parse_speed(speed, alias_rate(voice_id, aliases) or 1.0),
            options,
            audio_format,
            sample_rate,
            auto_mode,
            on_audio,
            on_done,
            on_error,
            bit_rate=bit_rate,
        )

    try:
        while True:
            message = json.loads(await websocket.receive_text())
            if message.get("close_socket"):
                break
            context_id = str(message.get("context_id", ""))
            text = message.get("text") or ""
            flush = bool(message.get("flush"))
            context = contexts.get(context_id)
            if message.get("close_context"):
                if context:
                    context.close(flush=False)
                continue
            if context is None:
                if not text and not flush:
                    continue
                if len(contexts) >= MAX_CONTEXTS:
                    raise ValueError(f"More than {MAX_CONTEXTS} open contexts")
                context = contexts[context_id] = await open_context(context_id, message)
            context.push(text, flush=flush)
    except WebSocketDisconnect:
        pass
    except (ValueError, TypeError, KeyError, AttributeError) as e:
        await websocket.close(code=1008, reason=str(e)[:120])
    finally:
        for context in contexts.values():
            context.cancel()
