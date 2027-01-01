"""TTS service using model and voice managers."""

import asyncio
import hashlib
import os
import re
import tempfile
import time
from collections import deque
from contextlib import aclosing, suppress
from typing import AsyncGenerator, Dict, List, Optional, Tuple

import numpy as np
import torch
from loguru import logger

from ..core.config import settings
from ..inference.base import AudioChunk
from ..inference.kokoro_v1 import VOICE_CACHE_SIZE, KokoroV1
from ..inference.model_manager import (
    ModelManager,
    get_manager as get_model_manager,
)
from ..inference.voice_manager import get_manager as get_voice_manager
from ..structures.schemas import NormalizationOptions, clamp_rate
from .audio import AudioFilterStream, AudioNormalizer, AudioService
from .streaming_audio_writer import StreamingAudioWriter, set_wav_sizes
from .text_processing.text_processor import (
    check_pause_budget,
    smart_split,
    split_by_voice,
)


def _prune_oldest(directory: str, keep: int) -> None:
    entries = sorted(os.scandir(directory), key=lambda e: e.stat().st_mtime)
    for entry in entries[:-keep]:
        try:
            os.remove(entry.path)
        except OSError:
            pass


class TTSService:
    """Text-to-speech service."""

    # Limit concurrent chunk processing
    _chunk_semaphore = asyncio.Semaphore(4)

    def __init__(self):
        """Initialize service."""
        self.model_manager: Optional[ModelManager] = None
        self._voice_manager = None

    @classmethod
    async def create(cls) -> "TTSService":
        """Create and initialize TTSService instance."""
        service = cls()
        service.model_manager = await get_model_manager()
        service._voice_manager = await get_voice_manager()
        return service

    async def _process_chunk(
        self,
        chunk_text: str,
        tokens: List[int],
        voice_name: str,
        voice_path: str,
        speed: float,
        writer: StreamingAudioWriter,
        output_format: Optional[str] = None,
        is_first: bool = False,
        is_last: bool = False,
        volume_multiplier: Optional[float] = 1.0,
        normalizer: Optional[AudioNormalizer] = None,
        lang_code: Optional[str] = None,
        return_timestamps: Optional[bool] = False,
    ) -> AsyncGenerator[AudioChunk, None]:
        """Process tokens into audio."""
        async with self._chunk_semaphore:
            # Handle stream finalization
            if is_last:
                # Skip format conversion for raw audio mode
                if not output_format:
                    yield AudioChunk(np.array([], dtype=np.int16), output=b"")
                    return
                chunk_data = await AudioService.convert_audio(
                    AudioChunk(
                        np.array([], dtype=np.float32)
                    ),  # Dummy data for type checking
                    output_format,
                    writer,
                    speed,
                    "",
                    normalizer=normalizer,
                    is_last_chunk=True,
                )
                yield chunk_data
                return

            # Skip empty chunks
            if not tokens and not chunk_text:
                return

            await self.model_manager.ensure_backend()
            backend = self.model_manager.get_backend()

            # Generate audio using pre-warmed model
            if isinstance(backend, KokoroV1):
                chunk_index = 0
                # For Kokoro V1, pass text and voice info with lang_code
                async for chunk_data in self.model_manager.generate(
                    chunk_text,
                    (voice_name, voice_path),
                    speed=speed,
                    lang_code=lang_code,
                    return_timestamps=return_timestamps,
                ):
                    chunk_data.audio *= volume_multiplier
                    # For streaming, convert to bytes
                    if output_format:
                        chunk_data = await AudioService.convert_audio(
                            chunk_data,
                            output_format,
                            writer,
                            speed,
                            chunk_text,
                            is_last_chunk=is_last,
                            normalizer=normalizer,
                        )
                        yield chunk_data
                    else:
                        chunk_data = AudioService.trim_audio(
                            chunk_data, chunk_text, speed, is_last, normalizer
                        )
                        yield chunk_data
                    chunk_index += 1
            else:
                # For legacy backends, load voice tensor
                voice_tensor = await self._voice_manager.load_voice(
                    voice_name, device=backend.device
                )
                chunk_data = await self.model_manager.generate(
                    tokens,
                    voice_tensor,
                    speed=speed,
                    return_timestamps=return_timestamps,
                )

                if chunk_data.audio is None:
                    logger.error("Model generated None for audio chunk")
                    return

                if len(chunk_data.audio) == 0:
                    logger.error("Model generated empty audio chunk")
                    return

                chunk_data.audio *= volume_multiplier

                # For streaming, convert to bytes
                if output_format:
                    chunk_data = await AudioService.convert_audio(
                        chunk_data,
                        output_format,
                        writer,
                        speed,
                        chunk_text,
                        normalizer=normalizer,
                        is_last_chunk=is_last,
                    )
                    yield chunk_data
                else:
                    trimmed = AudioService.trim_audio(
                        chunk_data, chunk_text, speed, is_last, normalizer
                    )
                    yield trimmed

    async def _load_voice_from_path(self, path: str, weight: float):
        # Check if the path is None and raise a ValueError if it is not
        if not path:
            raise ValueError(f"Voice not found at path: {path}")

        logger.debug(f"Loading voice tensor from path: {path}")
        return torch.load(path, map_location="cpu", weights_only=True) * weight

    async def get_voices_path(self, voice: str) -> Tuple[str, str]:
        """Get voice path, handling combined voices.

        Args:
            voice: Voice name or combined voice names (e.g., 'af_jadzia+af_jessica')

        Returns:
            Tuple of (voice name to use, voice path to use)

        Raises:
            RuntimeError: If voice not found
        """
        try:
            # Split the voice on + and - and ensure that they get added to the list eg: hi+bob = ["hi","+","bob"]
            split_voice = re.split(r"([-+])", voice)

            # If it is only once voice there is no point in loading it up, doing nothing with it, then saving it
            if len(split_voice) == 1:
                # Since its a single voice the only time that the weight would matter is if voice_weight_normalization is off
                has_weight = "(" in voice and ")" in voice
                if not has_weight or settings.voice_weight_normalization:
                    voice_name = voice.split("(")[0].strip() if has_weight else voice
                    path = await self._voice_manager.get_voice_path(voice_name)
                    if not path:
                        raise RuntimeError(f"Voice not found: {voice_name}")
                    logger.debug(f"Using single voice path: {path}")
                    return voice_name, path

            total_weight = 0

            for voice_index in range(0, len(split_voice), 2):
                voice_object = split_voice[voice_index]

                if "(" in voice_object and ")" in voice_object:
                    voice_name = voice_object.split("(")[0].strip()
                    voice_weight = float(voice_object.split("(")[1].split(")")[0])
                else:
                    voice_name = voice_object
                    voice_weight = 1

                total_weight += voice_weight
                split_voice[voice_index] = (voice_name, voice_weight)

            # If voice_weight_normalization is false prevent normalizing the weights by setting the total_weight to 1 so it divides each weight by 1
            if settings.voice_weight_normalization == False:
                total_weight = 1

            # Load the first voice as the starting point for voices to be combined onto
            path = await self._voice_manager.get_voice_path(split_voice[0][0])
            combined_tensor = await self._load_voice_from_path(
                path, split_voice[0][1] / total_weight
            )

            # Loop through each + or - in split_voice so they can be applied to combined voice
            for operation_index in range(1, len(split_voice) - 1, 2):
                # Get the voice path of the voice 1 index ahead of the operator
                path = await self._voice_manager.get_voice_path(
                    split_voice[operation_index + 1][0]
                )
                voice_tensor = await self._load_voice_from_path(
                    path, split_voice[operation_index + 1][1] / total_weight
                )

                # Either add or subtract the voice from the current combined voice
                if split_voice[operation_index] == "+":
                    combined_tensor += voice_tensor
                else:
                    combined_tensor -= voice_tensor

            # Named by digest so the expression never becomes a path, and pruned so
            # distinct mixes can't fill the disk
            mix_dir = os.path.join(tempfile.gettempdir(), "kokoro_voice_mixes")
            os.makedirs(mix_dir, exist_ok=True)
            digest = hashlib.sha256(voice.encode()).hexdigest()[:32]
            combined_path = os.path.join(mix_dir, f"{digest}.pt")
            logger.debug(f"Saving combined voice to: {combined_path}")
            torch.save(combined_tensor, combined_path)
            with suppress(OSError):
                _prune_oldest(mix_dir, VOICE_CACHE_SIZE)
            return voice, combined_path
        except Exception as e:
            logger.error(f"Failed to get voice path: {e}")
            raise

    async def _split_multi_voice(
        self,
        text: str,
        voice: str,
        lang_code: Optional[str],
        normalization_options: Optional[NormalizationOptions],
        allow_voice_tags: bool = False,
    ) -> AsyncGenerator[
        Tuple[str, str, str, float, str, List[int], Optional[float]], None
    ]:
        """Chunk text across [voice:...] and [rate:...] segments.

        Yields (voice_name, voice_path, lang_code, rate, chunk_text, tokens, pause_s).
        Each distinct speaker is resolved once per request; the backend then
        caches its tensor and pipeline, so switching voices between chunks costs
        no extra model work.

        With allow_voice_tags off the text is one segment on the request voice,
        so a bracketed word is spoken rather than read as a speaker change.
        """
        resolved: Dict[str, Tuple[str, str]] = {}
        normalization_options = normalization_options or NormalizationOptions()
        segments = (
            split_by_voice(text, voice) if allow_voice_tags else [(voice, 1.0, text)]
        )

        for segment_voice, segment_rate, segment_text in segments:
            if segment_voice not in resolved:
                resolved[segment_voice] = await self.get_voices_path(segment_voice)
            voice_name, voice_path = resolved[segment_voice]

            # request lang_code wins, then default_voice_code setting, else each speaker gets the pipeline their prefix implies
            segment_lang = (
                lang_code or settings.default_voice_code or segment_voice[:1].lower()
            )
            logger.debug(
                f"Using voice path '{voice_path}' with lang_code '{segment_lang}'"
            )

            async for chunk_text, tokens, pause_duration_s in smart_split(
                segment_text,
                lang_code=segment_lang,
                normalization_options=normalization_options,
            ):
                yield (
                    voice_name,
                    voice_path,
                    segment_lang,
                    segment_rate,
                    chunk_text,
                    tokens,
                    pause_duration_s,
                )

    async def generate_audio_stream(
        self,
        text: str,
        voice: str,
        writer: StreamingAudioWriter,
        speed: float = 1.0,
        output_format: str = "wav",
        lang_code: Optional[str] = None,
        volume_multiplier: Optional[float] = 1.0,
        normalization_options: Optional[NormalizationOptions] = NormalizationOptions(),
        return_timestamps: Optional[bool] = False,
        allow_voice_tags: bool = False,
        timings: Optional[List[dict]] = None,
        silence_unspoken: bool = True,
    ) -> AsyncGenerator[AudioChunk, None]:
        """Generate and stream audio chunks."""
        check_pause_budget(text)
        use_filter = settings.speed_mode == "stretch" or settings.normalize_audio
        normalizer = AudioNormalizer()
        processor = None
        pending_words = deque()
        timeline = 0.0
        emitted_samples = 0
        chunk_index = 0

        async def run_filter(operation, *args):
            # A cancelled to_thread keeps running; join it before releasing its graph.
            task = asyncio.create_task(asyncio.to_thread(operation, *args))
            try:
                return await asyncio.shield(task)
            except asyncio.CancelledError:
                await task
                raise

        async def encode(chunk: AudioChunk, final: bool = False) -> AudioChunk:
            if output_format:
                return await AudioService.convert_audio(
                    chunk,
                    output_format,
                    writer,
                    trim_audio=False,
                    normalizer=normalizer,
                    is_last_chunk=final,
                )
            return chunk

        async def output_filtered(audio, final=False):
            nonlocal emitted_samples
            emitted_samples += len(audio)
            end = emitted_samples / 24000
            words = []
            while pending_words and (final or pending_words[0].start_time < end):
                words.append(pending_words.popleft())
            audio = np.clip(np.rint(audio * 32768), -32768, 32767).astype(np.int16)
            chunk = AudioChunk(audio, word_timestamps=words)
            if not output_format:
                chunk.audio = normalizer.normalize(audio)
            return await encode(chunk, final=final)

        try:
            # backstop for direct callers; routers check pre-stream for a clean 400
            await self.model_manager.ensure_backend()
            voice_name, voice_path, pipeline_lang_code = voice, None, lang_code

            # Process text in chunks with smart splitting, handling voice and pause tags
            async for (
                voice_name,
                voice_path,
                pipeline_lang_code,
                segment_rate,
                chunk_text,
                tokens,
                pause_duration_s,
            ) in self._split_multi_voice(
                text, voice, lang_code, normalization_options, allow_voice_tags
            ):
                effective_speed = clamp_rate(speed * segment_rate)
                factor = effective_speed if settings.speed_mode == "stretch" else 1.0
                if use_filter:
                    # Explicit rate changes are discontinuities: drain the old rate first.
                    if processor is not None and processor.speed != factor:
                        tail = await run_filter(processor.flush)
                        if len(tail):
                            yield await output_filtered(tail)
                        processor.close()
                        processor = None
                        timeline = emitted_samples / 24000
                    if processor is None:
                        processor = AudioFilterStream(
                            factor,
                            normalize=settings.normalize_audio,
                            gain=volume_multiplier,
                        )
                start = timeline

                if pause_duration_s is not None and pause_duration_s > 0:
                    # --- Handle Pause Chunk ---
                    try:
                        logger.debug(f"Generating {pause_duration_s}s silence chunk")
                        if use_filter:
                            samples = round(pause_duration_s * 24000)
                            # Bound allocations even for a long explicit pause.
                            for offset in range(0, samples, 24000):
                                silence = np.zeros(
                                    min(24000, samples - offset), np.float32
                                )
                                processed = await run_filter(processor.push, silence)
                                timeline += len(silence) / (24000 * factor)
                                if len(processed):
                                    yield await output_filtered(processed)
                        else:
                            silence_audio = np.zeros(
                                int(pause_duration_s * 24000), dtype=np.int16
                            )
                            pause_chunk = AudioChunk(
                                audio=silence_audio, word_timestamps=[]
                            )
                            if output_format:
                                formatted_pause_chunk = (
                                    await AudioService.convert_audio(
                                        pause_chunk,
                                        output_format,
                                        writer,
                                        speed=speed,
                                        chunk_text="",
                                        is_last_chunk=False,
                                        trim_audio=False,
                                        normalizer=normalizer,
                                    )
                                )
                                if formatted_pause_chunk.output:
                                    yield formatted_pause_chunk
                            elif len(pause_chunk.audio) > 0:
                                yield pause_chunk
                            timeline += pause_duration_s
                        chunk_index += 1
                        if timings is not None:
                            timings.append(
                                {
                                    "text": "",
                                    "start": round(start, 3),
                                    "end": round(timeline, 3),
                                }
                            )
                    except Exception as e:
                        logger.error(f"Failed to process pause chunk: {str(e)}")
                        continue

                elif tokens or chunk_text.strip():
                    # --- Handle Text Chunk ---
                    chunk_start_offset = start
                    model_speed = (
                        1.0 if settings.speed_mode == "stretch" else effective_speed
                    )
                    async with aclosing(
                        self._process_chunk(
                            chunk_text,
                            tokens,
                            voice_name,
                            voice_path,
                            model_speed,
                            writer,
                            output_format=None,
                            is_first=(chunk_index == 0),
                            volume_multiplier=(
                                1.0 if settings.normalize_audio else volume_multiplier
                            )
                            if use_filter
                            else volume_multiplier,
                            is_last=False,
                            normalizer=normalizer,
                            lang_code=pipeline_lang_code,
                            return_timestamps=return_timestamps,
                        )
                    ) as chunks:
                        async for chunk in chunks:
                            if chunk.audio is None or len(chunk.audio) == 0:
                                logger.warning(
                                    f"No audio generated for chunk: '{chunk_text[:100]}...'"
                                )
                                continue
                            if use_filter:
                                for word in chunk.word_timestamps or []:
                                    word.start_time = (
                                        timeline + max(0.0, word.start_time) / factor
                                    )
                                    word.end_time = (
                                        timeline + max(0.0, word.end_time) / factor
                                    )
                                    if allow_voice_tags:
                                        word.voice = voice_name
                                    pending_words.append(word)
                                timeline += len(chunk.audio) / (24000 * factor)
                                processed = await run_filter(
                                    processor.push, chunk.audio
                                )
                                if len(processed):
                                    yield await output_filtered(processed)
                            else:
                                if chunk.word_timestamps is not None:
                                    for timestamp in chunk.word_timestamps:
                                        timestamp.start_time += timeline
                                        timestamp.end_time += timeline
                                        if allow_voice_tags:
                                            timestamp.voice = voice_name
                                timeline += len(chunk.audio) / 24000
                                yield await encode(chunk)
                    chunk_index += 1
                    if timings is not None and timeline > chunk_start_offset:
                        entry = {
                            "text": chunk_text,
                            "start": round(chunk_start_offset, 3),
                            "end": round(timeline, 3),
                        }
                        if allow_voice_tags:
                            entry["voice"] = voice_name
                        timings.append(entry)

            if use_filter:
                if (
                    silence_unspoken
                    and timeline == 0
                    and settings.unspoken_input_pause_s > 0
                ):
                    samples = int(settings.unspoken_input_pause_s * 24000)
                    yield await output_filtered(
                        np.zeros(samples, np.float32), final=True
                    )
                elif processor is not None:
                    tail = await run_filter(processor.flush)
                    yield await output_filtered(tail, final=True)
            else:
                if (
                    silence_unspoken
                    and timeline == 0
                    and settings.unspoken_input_pause_s > 0
                ):
                    silence_chunk = AudioChunk(
                        audio=np.zeros(
                            int(settings.unspoken_input_pause_s * 24000),
                            dtype=np.int16,
                        ),
                        word_timestamps=[],
                    )
                    if output_format:
                        silence_chunk = await AudioService.convert_audio(
                            silence_chunk,
                            output_format,
                            writer,
                            speed=speed,
                            chunk_text="",
                            is_last_chunk=False,
                            trim_audio=False,
                            normalizer=normalizer,
                        )
                    yield silence_chunk
                    chunk_index += 1
                if chunk_index > 0:
                    async with aclosing(
                        self._process_chunk(
                            "",
                            [],
                            voice_name,
                            voice_path,
                            speed,
                            writer,
                            output_format=output_format,
                            is_first=False,
                            is_last=True,
                            volume_multiplier=volume_multiplier,
                            normalizer=normalizer,
                            lang_code=pipeline_lang_code,
                        )
                    ) as final_chunks:
                        async for chunk_data in final_chunks:
                            if chunk_data.output is not None:
                                yield chunk_data
        except Exception as e:
            logger.error(f"Error in phoneme audio generation: {str(e)}")
            raise e
        finally:
            if processor is not None:
                processor.close()
            if output_format and writer is not None:
                writer.close()

    async def generate_audio(
        self,
        text: str,
        voice: str,
        writer: StreamingAudioWriter,
        speed: float = 1.0,
        return_timestamps: bool = False,
        volume_multiplier: Optional[float] = 1.0,
        normalization_options: Optional[NormalizationOptions] = NormalizationOptions(),
        lang_code: Optional[str] = None,
        allow_voice_tags: bool = False,
        output_format: str = "wav",
    ) -> AudioChunk:
        """Generate complete audio for text, encoding chunks as they arrive."""
        output_parts = []
        word_timestamps = []

        try:
            async for audio_stream_data in self.generate_audio_stream(
                text,
                voice,
                writer,
                speed=speed,
                volume_multiplier=volume_multiplier,
                normalization_options=normalization_options,
                return_timestamps=return_timestamps,
                lang_code=lang_code,
                output_format=output_format,
                allow_voice_tags=allow_voice_tags,
            ):
                if audio_stream_data.output:
                    output_parts.append(audio_stream_data.output)
                if audio_stream_data.word_timestamps:
                    word_timestamps += audio_stream_data.word_timestamps

            if not output_parts:
                raise ValueError("Input contains no speakable text")

            output = b"".join(output_parts)
            if output_format == "wav":
                output = set_wav_sizes(output)
            return AudioChunk(np.array([], dtype=np.int16), word_timestamps, output)
        except Exception as e:
            logger.error(f"Error in audio generation: {str(e)}")
            raise

    async def list_voices(self) -> List[str]:
        """List available voices."""
        return await self._voice_manager.list_voices()

    async def generate_from_phonemes(
        self,
        phonemes: str,
        voice: str,
        speed: float = 1.0,
        lang_code: Optional[str] = None,
    ) -> Tuple[np.ndarray, float]:
        """Generate audio directly from phonemes.

        Args:
            phonemes: Phonemes in Kokoro format
            voice: Voice name
            speed: Speed multiplier
            lang_code: Optional language code override

        Returns:
            Tuple of (audio array, processing time)
        """
        start_time = time.time()
        try:
            async with self.model_manager.hold():
                await self.model_manager.ensure_backend()
                backend = self.model_manager.get_backend()
                voice_name, voice_path = await self.get_voices_path(voice)

                if isinstance(backend, KokoroV1):
                    # For Kokoro V1, use generate_from_tokens with raw phonemes
                    result = None
                    pipeline_lang_code = (
                        lang_code or settings.default_voice_code or voice[:1].lower()
                    )
                    logger.info(
                        f"Using lang_code '{pipeline_lang_code}' for voice '{voice_name}' in phoneme pipeline"
                    )

                    try:
                        # Use backend's pipeline management
                        for r in backend._get_pipeline(
                            pipeline_lang_code
                        ).generate_from_tokens(
                            tokens=phonemes,  # Pass raw phonemes string
                            voice=voice_path,
                            speed=speed,
                        ):
                            if r.audio is not None:
                                result = r
                                break
                    except Exception as e:
                        logger.error(f"Failed to generate from phonemes: {e}")
                        raise RuntimeError(f"Phoneme generation failed: {e}")

                    if result is None or result.audio is None:
                        raise ValueError("No audio generated")

                    processing_time = time.time() - start_time
                    return result.audio.numpy(), processing_time
                else:
                    raise ValueError(
                        "Phoneme generation only supported with Kokoro V1 backend"
                    )

        except Exception as e:
            logger.error(f"Error in phoneme audio generation: {str(e)}")
            raise
