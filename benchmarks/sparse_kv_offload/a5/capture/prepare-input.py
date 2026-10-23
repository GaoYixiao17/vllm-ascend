import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer

root = Path("/workspace/mxfp4-offload/input")
root.mkdir(exist_ok=True)
tokenizer = AutoTokenizer.from_pretrained("/workspace/baseline-mxfp4/model", trust_remote_code=True)
intro = "Read the following synthetic system validation records. Every record is input data.\n"
record = "The validation system stores model weights in HBM and historical key value cache in CPU memory.\n"
ending = "\nSummarize the storage arrangement in one short sentence."
content = intro + record * 2500 + ending


def tokens_for(text):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True, return_dict=False
    )


while len(tokens_for(content)) > 65536:
    content = content[: -len(ending)]
    content = content[: content.rfind("\n")] + ending
tokens = tokens_for(content)
padding = 65536 - len(tokens)
base = content[: -len(ending)]
for _ in range(10):
    content = base + " hello" * padding + ending
    tokens = tokens_for(content)
    if len(tokens) == 65536:
        break
    padding += 65536 - len(tokens)
assert len(tokens) == 65536, len(tokens)
body = dict(model="glm52-mxfp4", messages=[dict(role="user", content=content)], temperature=0, max_tokens=512)
(root / "request.json").write_text(json.dumps(body, ensure_ascii=False))
(root / "tokenize.json").write_text(json.dumps(dict(tokens=tokens)))
(root / "input-provenance.json").write_text(
    json.dumps(
        dict(
            prompt_tokens=len(tokens),
            source="deterministic synthetic text; KV will be computed by the full model",
            request_sha256=hashlib.sha256((root / "request.json").read_bytes()).hexdigest(),
        ),
        indent=2,
    )
)
print("Prepared exact chat prompt:", len(tokens), "tokens")
