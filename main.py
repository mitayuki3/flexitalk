"""
Irodori-TTS ベースモデルを使用した Gradio GUI
"""

import os
import hashlib
import tempfile
import threading
from datetime import datetime
from pathlib import Path

import gradio as gr
import numpy as np
from huggingface_hub import hf_hub_download
import torch
import torchaudio

from irodori_tts.inference_runtime import (
    RuntimeKey,
    SamplingRequest,
    get_cached_runtime,
    default_runtime_device,
)
from irodori_tts.inference_runtime import _load_audio
from voice_files import (
    NO_VOICE_OPTION,
    VOICE_EXTENSIONS,
    _get_output_subdir,
    get_voice_file_choices,
)

# ── 設定 ──────────────────────────────────────────────
HF_REPO_ID = os.environ.get("FLEXITALK_HF_REPO_ID", "Aratako/Irodori-TTS-v4.1-Small-MF")
HF_FILENAME = os.environ.get("FLEXITALK_HF_FILENAME", "model.safetensors")
MODEL_CHOICES = [
    ("4 Large", "Aratako/Irodori-TTS-v4-Large"),
    ("4.1 Small", "Aratako/Irodori-TTS-v4.1-Small"),
    ("4.1 Small MF", "Aratako/Irodori-TTS-v4.1-Small-MF"),
]
MEANFLOW_REPO_ID = "Aratako/Irodori-TTS-v4.1-Small-MF"
if HF_REPO_ID not in {repo_id for _, repo_id in MODEL_CHOICES}:
    MODEL_CHOICES.append((HF_REPO_ID, HF_REPO_ID))


def _is_meanflow_model(repo_id: str | None) -> bool:
    return repo_id == MEANFLOW_REPO_ID


def _show_rf_control(repo_id: str | None):
    return gr.update(visible=not _is_meanflow_model(repo_id))


def _show_meanflow_control(repo_id: str | None):
    return gr.update(visible=_is_meanflow_model(repo_id))

MODEL_DEVICE = default_runtime_device()
CODEC_DEVICE = default_runtime_device()
MODEL_PRECISION = "bf16" if MODEL_DEVICE == "cuda" else "fp32"
CODEC_PRECISION = "bf16" if CODEC_DEVICE == "cuda" else "fp32"

OUT_DIR = Path(os.environ.get("FLEXITALK_OUTPUT_DIR", "outputs"))
VOICES_DIR = Path(os.environ.get("FLEXITALK_VOICES_DIR", "voices"))
MAX_AUDIO_OUTPUTS = int(os.environ.get("FLEXITALK_MAX_AUDIO_OUTPUTS", 20))
AUDIO_BITRATE = int(os.environ.get("FLEXITALK_AUDIO_BITRATE", "192000"))
_REFERENCE_LATENT_LOCK = threading.Lock()
MAX_REFERENCE_VOICE_FILES = 20

# チェックポイントパスをキャッシュ（毎回ダウンロードしない）
_CHECKPOINT_PATHS: dict[str, str] = {}
_MODEL_STATUS_LOCK = threading.Lock()
_MODEL_STATUS = "⏳ モデルを読み込み中..."
_MODEL_LOAD_COMPLETE = threading.Event()

# 拡張子のドットを削除
EXTENSION_CHOICES = [ext.lstrip(".") for ext in VOICE_EXTENSIONS]


def _get_checkpoint_path(repo_id: str = HF_REPO_ID) -> str:
    if repo_id not in _CHECKPOINT_PATHS:
        _CHECKPOINT_PATHS[repo_id] = hf_hub_download(
            repo_id=repo_id,
            filename=HF_FILENAME,
        )
    return _CHECKPOINT_PATHS[repo_id]


def _extract_non_empty_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if line.strip()]


def _parse_seed(seed: str | int | None) -> int | None:
    if seed is None:
        return None
    try:
        return int(str(seed).strip())
    except (TypeError, ValueError):
        return None


def _set_model_status(status: str) -> None:
    global _MODEL_STATUS
    with _MODEL_STATUS_LOCK:
        _MODEL_STATUS = status


def _get_model_status() -> str:
    with _MODEL_STATUS_LOCK:
        return _MODEL_STATUS


def _stream_model_status():
    status = _get_model_status()
    yield status

    if not _MODEL_LOAD_COMPLETE.is_set():
        _MODEL_LOAD_COMPLETE.wait()
        final_status = _get_model_status()
        if final_status != status:
            yield final_status


def _synthesize_text_lines(
    text_list: list[str],
    audio_outputs: list[str],
    text: str,
    model_repo_id: str,
    voice_name: str,
    use_last_audio: bool,
    last_audio_path: str,
    num_steps: int = 20,
    text_cfg_scale: float = 3.0,
    speaker_cfg_scale: float = 5.0,
    caption: str = "",
    output_format: str = "ogg",
    autoplay_audio: str | None = "",
    autoplay_text: str = "",
    seed: str | int | None = None,
    ref_latent_paths: list[str] | None = None,
):
    """テキストを行ごとに分割して合成し、生成された音声ファイルのパスをリストに追加して返すジェネレーター

    - 空行は無視
    - 最大行数は `MAX_AUDIO_OUTPUTS` に制限
    """
    audio_outputs = list(audio_outputs)
    lines = _extract_non_empty_lines(text)
    if not lines:
        raise gr.Error("テキストを入力してください。")
    if len(lines) > MAX_AUDIO_OUTPUTS:
        raise gr.Error(f"最大 {MAX_AUDIO_OUTPUTS} 行までです。")
    text_list = list(text_list) + lines[:MAX_AUDIO_OUTPUTS]
    # Clear the autoplay target before any history-only update can rerender audio.
    autoplay_audio = None
    autoplay_text = ""
    yield [text_list, audio_outputs, last_audio_path, autoplay_audio, autoplay_text]

    for i in range(min(len(lines), MAX_AUDIO_OUTPUTS)):
        if use_last_audio and last_audio_path:
            voice_name = last_audio_path
        audio = synthesize(
            lines[i],
            model_repo_id,
            voice_name,
            num_steps,
            text_cfg_scale,
            speaker_cfg_scale,
            caption,
            output_format,
            seed,
            ref_latent_paths if not (use_last_audio and last_audio_path) else None,
        )
        audio_outputs.append(audio)
        last_audio_path = audio
        autoplay_audio = audio
        autoplay_text = lines[i]
        yield [text_list, audio_outputs, last_audio_path, autoplay_audio, autoplay_text]


def synthesize_rf_text_lines(
    text_list: list[str],
    audio_outputs: list[str],
    text: str,
    model_repo_id: str,
    voice_name: str,
    use_last_audio: bool,
    last_audio_path: str,
    num_steps: int,
    text_cfg_scale: float,
    speaker_cfg_scale: float,
    caption: str,
    output_format: str,
    autoplay_audio: str | None,
    autoplay_text: str,
    seed: str | int | None,
    ref_latent_paths: list[str],
):
    """Synthesize with RF sampling controls supplied by the UI."""
    yield from _synthesize_text_lines(
        text_list, audio_outputs, text, model_repo_id, voice_name,
        use_last_audio, last_audio_path, num_steps, text_cfg_scale,
        speaker_cfg_scale, caption, output_format, autoplay_audio,
        autoplay_text, seed, ref_latent_paths,
    )


def synthesize_meanflow_text_lines(
    text_list: list[str],
    audio_outputs: list[str],
    text: str,
    model_repo_id: str,
    voice_name: str,
    use_last_audio: bool,
    last_audio_path: str,
    num_steps: int,
    caption: str = "",
    output_format: str = "ogg",
    autoplay_audio: str | None = "",
    autoplay_text: str = "",
    seed: str | int | None = None,
    ref_latent_paths: list[str] | None = None,
):
    """Synthesize with MeanFlow steps and runtime CFG explicitly disabled."""
    yield from _synthesize_text_lines(
        text_list, audio_outputs, text, model_repo_id, voice_name,
        use_last_audio, last_audio_path, num_steps, 0.0, 0.0,
        caption, output_format, autoplay_audio, autoplay_text, seed,
        ref_latent_paths,
    )


def _voice_list_dropdown() -> gr.Dropdown:
    return gr.Dropdown(
        label="参照音声",
        choices=get_voice_file_choices(VOICES_DIR),
        value=NO_VOICE_OPTION,
    )


def _refresh_voice_choices():
    return gr.update(choices=get_voice_file_choices(VOICES_DIR))


def _add_reference_voice(file_count: int) -> int:
    current_count = max(0, int(file_count or 0))
    if current_count >= MAX_REFERENCE_VOICE_FILES - 1:
        raise gr.Error(f"参照音声は最大 {MAX_REFERENCE_VOICE_FILES} ファイルまでです。")
    return current_count + 1


def _reference_voice_visibility(index: int):
    def update_visibility(file_count: int):
        return gr.update(visible=index <= max(0, int(file_count or 0)))

    return update_visibility


def prepare_reference_latent(
    voice_name: str,
    model_repo_id: str,
    *additional_voice_names: str | None,
) -> list[str]:
    """参照音声を個別に encode し、クリップごとの永続キャッシュを返す。"""
    selected_voices = [voice_name, *additional_voice_names]
    source_paths = [
        VOICES_DIR / selected
        for selected in selected_voices
        if selected and selected != NO_VOICE_OPTION and (VOICES_DIR / selected).is_file()
    ]
    if not source_paths:
        print("[reference-latent] no reference audio selected", flush=True)
        return []

    ckpt_path = _get_checkpoint_path(model_repo_id)
    key = RuntimeKey(
        checkpoint=ckpt_path,
        model_device=MODEL_DEVICE,
        codec_device=CODEC_DEVICE,
        model_precision=MODEL_PRECISION,
        codec_precision=CODEC_PRECISION,
    )
    cache_dir = OUT_DIR / "reference_latents"
    latent_paths = []
    with _REFERENCE_LATENT_LOCK:
        runtime = None
        for path in source_paths:
            source_hash = hashlib.sha256()
            with path.open("rb") as source_file:
                for chunk in iter(lambda: source_file.read(1024 * 1024), b""):
                    source_hash.update(chunk)
            cache_identity = (
                source_hash.hexdigest(),
                key.checkpoint,
                key.model_device,
                key.codec_repo,
                key.codec_device,
                key.model_precision,
                key.codec_precision,
                str(key.codec_deterministic_encode),
                str(key.codec_deterministic_decode),
            )
            cache_digest = hashlib.sha256("\0".join(cache_identity).encode("utf-8")).hexdigest()
            latent_path = cache_dir / f"{cache_digest}.pt"
            if latent_path.is_file():
                print(f"[reference-latent] cache hit: {path} -> {latent_path}", flush=True)
                latent_paths.append(str(latent_path))
                continue

            print(f"[reference-latent] cache miss; encoding: {path}", flush=True)
            if runtime is None:
                runtime, _ = get_cached_runtime(key)
            wav, sample_rate = _load_audio(str(path))
            latent = runtime.codec.encode_waveform(
                wav.unsqueeze(0),
                sample_rate=int(sample_rate),
                normalize_db=-16.0,
                ensure_max=True,
            ).cpu()
            cache_dir.mkdir(parents=True, exist_ok=True)
            temp_fd, temp_name = tempfile.mkstemp(
                prefix=f"{cache_digest}.", suffix=".tmp", dir=cache_dir
            )
            os.close(temp_fd)
            temp_path = Path(temp_name)
            try:
                torch.save(latent, temp_path)
                temp_path.replace(latent_path)
            finally:
                temp_path.unlink(missing_ok=True)
            print(
                f"[reference-latent] generated: {latent_path} "
                f"shape={tuple(latent.shape)} dtype={latent.dtype}",
                flush=True,
            )
            latent_paths.append(str(latent_path))
    return latent_paths


def synthesize(
    text: str,
    model_repo_id: str,
    voice_name: str,
    num_steps: int = 20,
    text_cfg_scale: float = 3.0,
    speaker_cfg_scale: float = 5.0,
    caption: str = "",
    output_format: str = "ogg",
    seed: str | int | None = None,
    ref_latent_paths: list[str] | None = None,
) -> str:
    """テキストとボイス名を受け取り、指定された形式の音声ファイルのパスを返す。

    初回呼び出し時にモデルをダウンロード＆ロード。
    2回目以降はキャッシュされたモデルを即座に再利用。
    """
    if not text.strip():
        raise gr.Error("テキストを入力してください。")

    ckpt_path = _get_checkpoint_path(model_repo_id)
    key = RuntimeKey(
        checkpoint=ckpt_path,
        model_device=MODEL_DEVICE,
        codec_device=CODEC_DEVICE,
        model_precision=MODEL_PRECISION,
        codec_precision=CODEC_PRECISION,
    )
    runtime, _ = get_cached_runtime(key)

    ref_wav = None
    if voice_name != NO_VOICE_OPTION:
        candidate_path = VOICES_DIR / voice_name
        if candidate_path.exists() and candidate_path.is_file():
            ref_wav = str(candidate_path)

    cached_latents = [
        path for path in (ref_latent_paths or []) if path and Path(path).is_file()
    ]
    use_cached_latent = bool(cached_latents)
    req = SamplingRequest(
        text=text.strip(),
        caption=caption.strip() or None,
        ref_wav=None if use_cached_latent else ref_wav,
        ref_latents=cached_latents if use_cached_latent else None,
        no_ref=voice_name == NO_VOICE_OPTION and not use_cached_latent,
        num_steps=num_steps,
        cfg_scale_text=text_cfg_scale,
        cfg_scale_speaker=speaker_cfg_scale,
        seed=_parse_seed(seed),
    )
    def stdout_log(msg: str) -> None:
        print(msg, flush=True)
    result = runtime.synthesize(req, log_fn=stdout_log)

    audio_tensor: torch.Tensor = result.audio.cpu()
    sample_rate = int(result.sample_rate)

    # ボイス名に応じたサブディレクトリに保存
    out_subdir = OUT_DIR / _get_output_subdir(voice_name)
    out_subdir.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%dT%H%M%S%f")
    tmp_path = str(out_subdir / f"{timestamp}.{output_format}")
    torchaudio.save(tmp_path, audio_tensor, sample_rate, compression=AUDIO_BITRATE)

    return tmp_path


# ── UI 構築 ───────────────────────────────────────────
with gr.Blocks(title="FlexiTalk") as demo:
    # 生成されたテキストのリスト
    text_list = gr.State([])
    # 生成された音声ファイルのパスのリスト
    audio_outputs = gr.State([])
    # 最後に合成した音声のパス
    last_audio_path = gr.State("")
    # 新たに生成された音声だけを自動再生する対象
    autoplay_audio = gr.State(None)
    # 自動再生プレイヤーのラベルに表示するテキスト
    autoplay_text = gr.State("")
    with gr.Row():
        with gr.Column(scale=1):
            model_status = gr.Textbox(
                label="モデル状態",
                value=_get_model_status(),
                interactive=False,
                max_lines=2,
            )
            model_dropdown = gr.Dropdown(
                label="モデル",
                choices=MODEL_CHOICES,
                value=HF_REPO_ID,
            )
            demo.load(
                fn=_stream_model_status,
                inputs=[],
                outputs=[model_status],
                show_progress="hidden",
            )
            text_input = gr.Textbox(
                label="テキスト入力",
                placeholder="ここに読み上げたい日本語テキストを入力してください…",
                value="こんにちは、私はAIです。これは音声合成のテストです。",
                lines=5,
            )
            voice_dropdown = _voice_list_dropdown()
            ref_latent_state = gr.State([])
            reference_file_count = gr.State(0)
            with gr.Row():
                add_reference_file_btn = gr.Button("参照音声ファイルを追加", variant="secondary")
                gr.Markdown("ファイル一覧から選択し、表示順に個別 encode してから連結します。")
            additional_voice_dropdowns = [
                gr.Dropdown(
                    label=f"参照音声 {index + 2}",
                    choices=get_voice_file_choices(VOICES_DIR),
                    value=NO_VOICE_OPTION,
                    visible=False,
                    key=f"reference-voice-{index}",
                )
                for index in range(MAX_REFERENCE_VOICE_FILES - 1)
            ]
            reference_inputs = [voice_dropdown, model_dropdown, *additional_voice_dropdowns]

            for component in [voice_dropdown, model_dropdown, *additional_voice_dropdowns]:
                component.change(
                    fn=prepare_reference_latent,
                    inputs=reference_inputs,
                    outputs=[ref_latent_state],
                    show_progress="minimal",
                )

            for index, component in enumerate(additional_voice_dropdowns):
                add_reference_file_btn.click(
                    fn=_reference_voice_visibility(index),
                    inputs=[reference_file_count],
                    outputs=[component],
                    show_progress="hidden",
                )

            add_reference_file_btn.click(
                fn=_add_reference_voice,
                inputs=[reference_file_count],
                outputs=[reference_file_count],
                show_progress="hidden",
            )
            use_last_audio_checkbox = gr.Checkbox(
                label="最後に合成した音声を参照音声にする",
                value=False,
            )
            refresh_voice_list_btn = gr.Button(
                "一覧更新",
                variant="secondary",
            )
            num_steps_slider = gr.Slider(
                label="Rectified Flow ステップ数",
                minimum=1,
                maximum=100,
                value=20,
                step=1,
                visible=not _is_meanflow_model(HF_REPO_ID),
            )
            meanflow_num_steps_slider = gr.Slider(
                label="MeanFlow ステップ数",
                minimum=1,
                maximum=100,
                value=4,
                step=1,
                visible=_is_meanflow_model(HF_REPO_ID),
            )
            text_cfg_scale_slider = gr.Slider(
                label="Text CFG Scale",
                minimum=0.0,
                maximum=10.0,
                value=3.0,
                step=1/4,
                visible=not _is_meanflow_model(HF_REPO_ID),
            )
            caption_input = gr.Textbox(
                label="Voice Design キャプション（任意）",
                placeholder="例: 落ち着いた女性の声で、やわらかく自然に…",
                lines=2,
            )
            speaker_cfg_scale_slider = gr.Slider(
                label="Speaker CFG Scale",
                minimum=0.0,
                maximum=10.0,
                value=3.0,
                step=1/4,
                visible=not _is_meanflow_model(HF_REPO_ID),
            )
            seed_input = gr.Number(
                label="Seed（任意）",
                placeholder="空欄または整数以外はランダム",
            )
            output_format_radio = gr.Radio(
                label="出力形式",
                choices=EXTENSION_CHOICES,
                value="ogg",
            )
            rf_synthesize_btn = gr.Button(
                "🔊 合成 (Rectified Flow)",
                variant="primary",
                size="lg",
                visible=not _is_meanflow_model(HF_REPO_ID),
            )
            meanflow_synthesize_btn = gr.Button(
                "🔊 合成 (MeanFlow)",
                variant="primary",
                size="lg",
                visible=_is_meanflow_model(HF_REPO_ID),
            )
            with gr.Accordion("情報", open=False):
                gr.Markdown(
                    f"- 初期モデル: `{HF_REPO_ID}`\n"
                    f"- デバイス: `{MODEL_DEVICE}`\n"
                    f"- 精度: `{MODEL_PRECISION}`\n"
                )
        with gr.Column(scale=1):
            @gr.render(inputs=[autoplay_audio, autoplay_text])
            def render_autoplay(_autoplay_audio, _autoplay_text) -> None:
                gr.Audio(
                    key='audio-autoplay',
                    value=_autoplay_audio,
                    label=_autoplay_text,
                    interactive=False,
                    autoplay=True,
                )
            erase_history_btn = gr.Button(
                "🗑️ 履歴を消去",
            )
            @gr.render(inputs=[text_list, audio_outputs])
            def render_audio_outputs(_text_list, audio_list) -> None:
                for i, text in enumerate(_text_list):
                    audio = audio_list[i] if i < len(audio_list) else None
                    gr.Audio(
                        key=f"audio-{i}",
                        value=audio,
                        label=text,
                        interactive=False,
                    )

    for component in [voice_dropdown, *additional_voice_dropdowns]:
        refresh_voice_list_btn.click(
            fn=_refresh_voice_choices,
            inputs=[],
            outputs=[component],
            show_progress="hidden",
        )

    for component in (
        num_steps_slider,
        text_cfg_scale_slider,
        speaker_cfg_scale_slider,
        rf_synthesize_btn,
    ):
        model_dropdown.change(
            fn=_show_rf_control,
            inputs=[model_dropdown],
            outputs=[component],
            show_progress="hidden",
        )

    for component in (meanflow_num_steps_slider, meanflow_synthesize_btn):
        model_dropdown.change(
            fn=_show_meanflow_control,
            inputs=[model_dropdown],
            outputs=[component],
            show_progress="hidden",
        )

    rf_synthesize_btn.click(
        fn=synthesize_rf_text_lines,
        inputs=[
            text_list,
            audio_outputs,
            text_input,
            model_dropdown,
            voice_dropdown,
            use_last_audio_checkbox,
            last_audio_path,
            num_steps_slider,
            text_cfg_scale_slider,
            speaker_cfg_scale_slider,
            caption_input,
            output_format_radio,
            autoplay_audio,
            autoplay_text,
            seed_input,
            ref_latent_state,
        ],
        outputs=[text_list, audio_outputs, last_audio_path, autoplay_audio, autoplay_text],
    )

    meanflow_synthesize_btn.click(
        fn=synthesize_meanflow_text_lines,
        inputs=[
            text_list,
            audio_outputs,
            text_input,
            model_dropdown,
            voice_dropdown,
            use_last_audio_checkbox,
            last_audio_path,
            meanflow_num_steps_slider,
            caption_input,
            output_format_radio,
            autoplay_audio,
            autoplay_text,
            seed_input,
            ref_latent_state,
        ],
        outputs=[text_list, audio_outputs, last_audio_path, autoplay_audio, autoplay_text],
    )

    # 履歴を消去ボタン
    erase_history_btn.click(
        fn=lambda: ([], [], "", None, ""),
        inputs=[],
        outputs=[text_list, audio_outputs, last_audio_path, autoplay_audio, autoplay_text],
    )


def load_model():
    _set_model_status("⏳ モデルを読み込み中...")
    try:
        ckpt_path = _get_checkpoint_path(HF_REPO_ID)
        key = RuntimeKey(
            checkpoint=ckpt_path,
            model_device=MODEL_DEVICE,
            codec_device=CODEC_DEVICE,
            model_precision=MODEL_PRECISION,
            codec_precision=CODEC_PRECISION,
        )
        print(f"loading model {ckpt_path}...")
        get_cached_runtime(key)
        print("model loaded")
        _set_model_status("✅ モデル読込完了")
    except Exception as exc:
        print(f"model loading failed: {exc}", flush=True)
        _set_model_status(f"❌ モデル読込失敗: {exc}")
    finally:
        _MODEL_LOAD_COMPLETE.set()


def main() -> None:
    # UI起動前にバックグラウンド開始
    threading.Thread(
        target=load_model,
        daemon=True
    ).start()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    VOICES_DIR.mkdir(parents=True, exist_ok=True)
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        allowed_paths=[str(OUT_DIR), str(VOICES_DIR)],
    )


if __name__ == "__main__":
    main()
