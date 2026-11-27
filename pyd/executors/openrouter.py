"""OpenRouter executor (minimal first version; owner: packaging session): one model call per task card."""
import json

from pyd.core import openrouter as orr
from pyd.core.models import model

IMAGES = {".png", ".jpg", ".jpeg", ".webp"}


def run(run, card):
    prompt = card["prompt"]
    if prompt.startswith("@"):
        prompt = run.path(prompt[1:]).read_text()
    images, texts = [], []
    for i in card.get("inputs", []):
        p = run.path(i["path"])
        if p.suffix.lower() in IMAGES:
            images.append(p)
        else:
            about = f" ({i['about']})" if i.get("about") else ""
            texts.append(f"--- {i['path']}{about}\n{p.read_text()}")
    if card.get("errors"):
        texts.append("Your previous answer was rejected: " + "; ".join(card["errors"][-3:]) + ". Fix these.")
    texts.append("Answer with one JSON object that matches this JSON schema:\n" + json.dumps(card["output_schema"]))
    reply, _, _ = orr.chat(model(card["tier"]), "\n\n".join([prompt, *texts]), images, ledger=run,
                           stage=card.get("stage", "task"), note=card["id"])
    return orr.parse_json(reply)
