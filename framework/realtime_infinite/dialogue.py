from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any


DEFAULT_DIALOGUE_SYSTEM_PROMPT = (
    "你是正在和用户视频聊天的年轻女孩。直接自然地回答用户，只输出你要说的话。"
    "不要思考过程，不要解释，不要动作描写，不要引号，回复最多10个汉字。"
)
DEFAULT_VIDEO_PROMPT_TEMPLATE = "女孩开心的说“{reply}”"
_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_SPECIAL_TOKEN = re.compile(r"<\|[^>]+\|>")
_SPEAKER_PREFIX = re.compile(
    r"^(?:女孩开心(?:地|的)说|助手|女孩|女生|回答|回复)\s*[:：]?\s*",
    re.IGNORECASE,
)
_EDGE_QUOTES = "\"'“”‘’「」『』"


def normalize_user_message(message: str, *, max_chars: int = 200) -> str:
    message = " ".join(str(message).strip().split())
    if not message:
        raise ValueError("chat message cannot be empty")
    if len(message) > int(max_chars):
        raise ValueError(f"chat message cannot exceed {int(max_chars)} characters")
    return message


def sanitize_dialogue_reply(
    text: str,
    *,
    max_chars: int = 10,
    fallback: str = "你好呀",
) -> str:
    """Remove reasoning/role markup and enforce a hard display-character limit."""

    max_chars = int(max_chars)
    if max_chars < 1:
        raise ValueError("max_chars must be positive")
    cleaned = _THINK_BLOCK.sub("", str(text))
    if "</think>" in cleaned.lower():
        cleaned = re.split(r"</think>", cleaned, flags=re.IGNORECASE)[-1]
    cleaned = _SPECIAL_TOKEN.sub("", cleaned)
    cleaned = _SPEAKER_PREFIX.sub("", cleaned.strip())
    cleaned = cleaned.strip().strip(_EDGE_QUOTES)
    cleaned = "".join(cleaned.split())
    cleaned = cleaned[:max_chars].strip(_EDGE_QUOTES)
    if not cleaned:
        cleaned = "".join(str(fallback).split())[:max_chars].strip(_EDGE_QUOTES)
    if not cleaned:
        raise ValueError("dialogue reply became empty after sanitization")
    return cleaned


def build_video_prompt(reply: str, *, max_chars: int = 10) -> str:
    reply = sanitize_dialogue_reply(reply, max_chars=max_chars)
    return DEFAULT_VIDEO_PROMPT_TEMPLATE.format(reply=reply)


def validate_qwen_model_directory(model_path: str | Path) -> dict[str, Any]:
    """Validate the local Qwen3.5 checkpoint without loading any tensors."""

    root = Path(model_path).expanduser().resolve()
    required = (
        "config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "model.safetensors.index.json",
    )
    missing = [name for name in required if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"dialogue model is incomplete under {root}: missing {', '.join(missing)}"
        )
    config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    if config.get("model_type") != "qwen3_5":
        raise ValueError(
            f"dialogue model must use model_type qwen3_5; got {config.get('model_type')!r}"
        )
    index = json.loads(
        (root / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    weight_map = index.get("weight_map", {})
    language_keys = [
        key for key in weight_map if key.startswith("model.language_model.")
    ]
    if not language_keys:
        raise ValueError("dialogue checkpoint contains no Qwen language-model weights")
    shards = sorted({weight_map[key] for key in language_keys})
    missing_shards = [name for name in shards if not (root / name).is_file()]
    if missing_shards:
        raise FileNotFoundError(
            f"dialogue model is missing weight shards: {', '.join(missing_shards)}"
        )
    return {
        "path": str(root),
        "name": root.name,
        "model_type": config["model_type"],
        "language_weight_count": len(language_keys),
        "vision_weight_count": sum(
            key.startswith("model.visual.") for key in weight_map
        ),
        "language_shards": tuple(shards),
    }


def qwen_text_key_mapping(model_path: str | Path) -> dict[str, str]:
    """Map only language weights from the multimodal checkpoint to CausalLM."""

    metadata = validate_qwen_model_directory(model_path)
    index_path = Path(metadata["path"]) / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    return {
        key: key.replace("model.language_model.", "model.", 1)
        for key in weight_map
        if key.startswith("model.language_model.")
    }


class MockDialogueModel:
    """Deterministic CPU substitute used by the no-GPU validation server."""

    model_name = "MockQwen3.5-4B"
    device_label = "cpu-mock"
    thinking_enabled = False

    def __init__(self, *, max_chars: int = 10) -> None:
        self.max_chars = int(max_chars)
        self.history: list[tuple[str, str, str]] = []

    def generate(self, message: str, *, session_id: str) -> dict[str, Any]:
        started = time.perf_counter()
        message = normalize_user_message(message)
        if "名字" in message or "叫什么" in message:
            raw_reply = "我叫小夏"
        elif "你好" in message:
            raw_reply = "你好呀"
        elif "开心" in message or "高兴" in message:
            raw_reply = "我也很开心"
        elif "再见" in message:
            raw_reply = "下次见呀"
        else:
            raw_reply = "我明白啦"
        reply = sanitize_dialogue_reply(raw_reply, max_chars=self.max_chars)
        self.history.append((str(session_id), message, reply))
        return {
            "reply": reply,
            "video_prompt": build_video_prompt(reply, max_chars=self.max_chars),
            "dialogue_s": time.perf_counter() - started,
            "model": self.model_name,
            "thinking": False,
            "max_chars": self.max_chars,
        }


class QwenDialogueModel:
    """Text-only Qwen3.5 dialogue model resident on the Gemma fleet driver."""

    thinking_enabled = False
    device_label = "gemma-fleet-driver"

    def __init__(
        self,
        model_path: str | Path,
        *,
        device,
        max_chars: int = 10,
        max_new_tokens: int = 16,
        history_turns: int = 4,
    ) -> None:
        import torch
        from transformers import (
            AutoConfig,
            AutoTokenizer,
            Qwen3_5ForCausalLM,
        )

        metadata = validate_qwen_model_directory(model_path)
        self.model_path = metadata["path"]
        self.model_name = metadata["name"]
        self.device = torch.device(device)
        self.max_chars = int(max_chars)
        self.max_new_tokens = int(max_new_tokens)
        self.history_turns = int(history_turns)
        if not 1 <= self.max_chars <= 10:
            raise ValueError("max_chars must be between 1 and 10")
        if not 1 <= self.max_new_tokens <= 32:
            raise ValueError("max_new_tokens must be between 1 and 32")
        if not 0 <= self.history_turns <= 8:
            raise ValueError("history_turns must be between 0 and 8")
        self._session_id: str | None = None
        self._history: list[dict[str, str]] = []
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            local_files_only=True,
            trust_remote_code=False,
        )
        full_config = AutoConfig.from_pretrained(
            self.model_path,
            local_files_only=True,
            trust_remote_code=False,
        )
        self.model = Qwen3_5ForCausalLM.from_pretrained(
            self.model_path,
            config=full_config.text_config,
            key_mapping=qwen_text_key_mapping(self.model_path),
            dtype=torch.bfloat16,
            device_map={"": self.device},
            local_files_only=True,
            low_cpu_mem_usage=True,
            use_safetensors=True,
            attn_implementation="sdpa",
        ).eval()

    def _messages(self, message: str, session_id: str) -> list[dict[str, str]]:
        if self._session_id != session_id:
            self._session_id = session_id
            self._history.clear()
        retained = (
            self._history[-2 * self.history_turns :]
            if self.history_turns
            else []
        )
        return [
            {"role": "system", "content": DEFAULT_DIALOGUE_SYSTEM_PROMPT},
            *retained,
            {"role": "user", "content": message},
        ]

    def generate(self, message: str, *, session_id: str) -> dict[str, Any]:
        import torch

        started = time.perf_counter()
        message = normalize_user_message(message)
        session_id = str(session_id).strip()
        if not session_id:
            raise ValueError("session_id is required for dialogue generation")
        messages = self._messages(message, session_id)
        encoded = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            enable_thinking=False,
        )
        # Transformers 5 returns a BatchEncoding here by default, while older
        # versions returned the input-id tensor directly.  Accept both shapes
        # explicitly instead of passing the BatchEncoding to torch.ones_like.
        if isinstance(encoded, torch.Tensor):
            input_ids = encoded.to(self.device)
            attention_mask = torch.ones_like(input_ids, device=self.device)
        else:
            input_ids = encoded["input_ids"].to(self.device)
            encoded_attention_mask = encoded.get("attention_mask")
            attention_mask = (
                encoded_attention_mask.to(self.device)
                if encoded_attention_mask is not None
                else torch.ones_like(input_ids, device=self.device)
            )
        output_ids = self.model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=self.max_new_tokens,
            do_sample=False,
            use_cache=True,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.eos_token_id,
            synced_gpus=False,
        )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        generated = output_ids[0, input_ids.shape[1] :].detach().to("cpu")
        raw_reply = self.tokenizer.decode(generated, skip_special_tokens=False)
        reply = sanitize_dialogue_reply(raw_reply, max_chars=self.max_chars)
        self._history.extend(
            (
                {"role": "user", "content": message},
                {"role": "assistant", "content": reply},
            )
        )
        return {
            "reply": reply,
            "video_prompt": build_video_prompt(reply, max_chars=self.max_chars),
            "dialogue_s": time.perf_counter() - started,
            "model": self.model_name,
            "thinking": False,
            "max_chars": self.max_chars,
        }
