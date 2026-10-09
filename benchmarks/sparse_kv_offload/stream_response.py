# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project

"""Strict SSE reader for an external diagnostic client; never requests on import."""

import json
import time


def _audit_payload(
    done, count, token_chunks, prompt_ids, prompt_id_chunks, tokens, content, usage, finish, failure=None
):
    audit = {
        "done": done,
        "chunks": count,
        "token_chunks": token_chunks,
        "prompt_token_ids_available": prompt_ids is not None,
        "prompt_token_ids_count": len(prompt_ids) if isinstance(prompt_ids, list) else None,
        "prompt_id_chunk_indices_zero_based": prompt_id_chunks,
        "output_token_ids_available": bool(tokens),
        "output_token_ids_count": len(tokens),
        "content_characters": len(content),
        "content_nonempty": bool(content.strip()),
        "usage": usage,
        "finish_reason": finish,
        "failure": failure,
    }
    if isinstance(usage, dict):
        audit["prompt_usage_matches_ids"] = usage.get("prompt_tokens") == audit["prompt_token_ids_count"]
        audit["completion_usage_matches_ids"] = usage.get("completion_tokens") == len(tokens)
    return audit


def read_stream(response, out, item_id):
    # Preserve raw events and partial output so failed streams remain diagnosable.
    content = []
    reasoning = []
    tokens = []
    token_chunks = 0
    prompt_ids = None
    prompt_id_chunk_indices = []
    finish = None
    stop_reason = None
    usage = None
    last = {}
    done = False
    count = 0
    base = out / f"item_{item_id:03d}"
    with (
        base.with_suffix(".sse").open("wb") as raw,
        base.with_suffix(".chunks.jsonl").open("w") as chunks,
        base.with_suffix(".partial.txt").open("w") as partial,
    ):
        data_lines = []
        for line in response:
            raw.write(line)
            raw.flush()
            text = line.decode("utf-8", errors="replace").rstrip("\r\n")
            if text.startswith("data:"):
                data_lines.append(text[5:].lstrip(" "))
                continue
            if text or not data_lines:
                continue
            event = "\n".join(data_lines)
            data_lines.clear()
            if event == "[DONE]":
                done = True
                break
            try:
                chunk = json.loads(event)
            except Exception as error:
                failure = f"invalid SSE JSON: {type(error).__name__}: {error}"
                base.with_suffix(".stream_audit.json").write_text(
                    json.dumps(
                        _audit_payload(
                            done,
                            count,
                            token_chunks,
                            prompt_ids,
                            prompt_id_chunk_indices,
                            tokens,
                            "".join(content),
                            usage,
                            finish,
                            failure,
                        ),
                        indent=2,
                    )
                )
                raise ValueError(failure) from error
            chunks.write(json.dumps({"received": time.time(), "chunk": chunk}, ensure_ascii=False) + "\n")
            chunks.flush()
            count += 1
            if "error" in chunk:
                failure = f"SSE error event: {chunk['error']}"
                base.with_suffix(".stream_audit.json").write_text(
                    json.dumps(
                        _audit_payload(
                            done,
                            count,
                            token_chunks,
                            prompt_ids,
                            prompt_id_chunk_indices,
                            tokens,
                            "".join(content),
                            usage,
                            finish,
                            failure,
                        ),
                        indent=2,
                    )
                )
                raise RuntimeError(failure)
            last = chunk
            if chunk.get("prompt_token_ids") is not None:
                prompt_id_chunk_indices.append(count - 1)
                if prompt_ids is not None and prompt_ids != chunk["prompt_token_ids"]:
                    failure = "prompt token IDs changed across chunks"
                    base.with_suffix(".stream_audit.json").write_text(
                        json.dumps(
                            _audit_payload(
                                done,
                                count,
                                token_chunks,
                                prompt_ids,
                                prompt_id_chunk_indices,
                                tokens,
                                "".join(content),
                                usage,
                                finish,
                                failure,
                            ),
                            indent=2,
                        )
                    )
                    raise ValueError(failure)
                prompt_ids = chunk["prompt_token_ids"]
            if chunk.get("usage") is not None:
                usage = chunk["usage"]
            for choice in chunk.get("choices", []):
                if choice.get("index", 0) != 0:
                    failure = "candidate expects a single choice"
                    base.with_suffix(".stream_audit.json").write_text(
                        json.dumps(
                            _audit_payload(
                                done,
                                count,
                                token_chunks,
                                prompt_ids,
                                prompt_id_chunk_indices,
                                tokens,
                                "".join(content),
                                usage,
                                finish,
                                failure,
                            ),
                            indent=2,
                        )
                    )
                    raise ValueError(failure)
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                content.append(piece)
                partial.write(piece)
                partial.flush()
                reasoning.append(delta.get("reasoning") or delta.get("reasoning_content") or "")
                if choice.get("token_ids") is not None:
                    tokens.extend(choice["token_ids"])
                    token_chunks += 1
                if choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
                    stop_reason = choice.get("stop_reason")

    text = "".join(content)
    audit = _audit_payload(done, count, token_chunks, prompt_ids, prompt_id_chunk_indices, tokens, text, usage, finish)
    failure = None
    if not done:
        failure = "SSE stream ended without [DONE]"
    elif finish is None:
        failure = "SSE stream has no finish_reason"
    elif not isinstance(usage, dict):
        failure = "SSE stream has no usage object"
    elif not isinstance(prompt_ids, list) or not prompt_ids:
        failure = "SSE stream has missing or empty prompt_token_ids"
    elif not tokens:
        failure = "SSE stream has missing or empty output token_ids"
    elif not text.strip():
        failure = "SSE stream has empty or whitespace-only content"
    elif any(type(usage.get(key)) is not int or usage[key] <= 0 for key in ("prompt_tokens", "completion_tokens")):
        failure = "SSE usage is missing positive integer prompt_tokens/completion_tokens"
    elif usage["prompt_tokens"] != len(prompt_ids):
        failure = f"prompt token usage mismatch: usage={usage['prompt_tokens']} prompt_token_ids={len(prompt_ids)}"
    elif usage["completion_tokens"] != len(tokens):
        failure = f"completion token usage mismatch: usage={usage['completion_tokens']} output_token_ids={len(tokens)}"
    if failure is not None:
        audit["failure"] = failure
        base.with_suffix(".stream_audit.json").write_text(json.dumps(audit, indent=2))
        raise ValueError(failure)

    base.with_suffix(".stream_audit.json").write_text(json.dumps(audit, indent=2))
    return {
        "id": last.get("id"),
        "object": "chat.completion",
        "model": last.get("model"),
        "created": last.get("created"),
        "system_fingerprint": last.get("system_fingerprint"),
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text, "reasoning": "".join(reasoning) or None},
                "finish_reason": finish,
                "stop_reason": stop_reason,
                "token_ids": tokens,
            }
        ],
        "usage": usage,
        "prompt_token_ids": prompt_ids,
    }
