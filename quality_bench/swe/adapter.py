"""Use the official text-action parser with the selected local SGLang route."""

import json
import os
import uuid
from functools import lru_cache
from pathlib import Path

from litellm import ModelResponse
from minisweagent.models.litellm_textbased_model import LitellmTextbasedModel
from transformers import AutoTokenizer

from quality_bench.client import generate


@lru_cache
def tokenizer(path, trust):
    return AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=trust)


class SGLangModel(LitellmTextbasedModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cfg = json.loads(os.environ["DOSAPP_SWE_CONFIG"])
        self.session = uuid.uuid4().hex
        self.turn = 0

    def serialize(self):
        data = super().serialize()
        if self.cfg["record_turns"]:
            data["info"]["turn_session"] = self.session
        return data

    def _query(self, messages, **kwargs):
        cfg = self.cfg
        tok = tokenizer(cfg["tokenizer"], cfg["trust_remote_code"])
        chat = [{"role": msg["role"], "content": msg["content"]} for msg in messages]
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        ids = tok.encode(prompt, add_special_tokens=False)
        reply, output_ids = generate(cfg["endpoint"], Path(cfg["work"]), ids, cfg["method"],
                                     cfg["max_tokens"], target=12288, return_ids=True)
        if cfg["record_turns"]:
            # The batch runner supplies the instance ID only in the saved trajectory.
            folder = Path(cfg["work"]) / "turns" / cfg["model"] / (".pending-" + self.session)
            folder.mkdir(parents=True, exist_ok=True)
            turn = self.turn + 1
            record = dict(turn=turn, input_ids=ids, output_ids=output_ids)
            (folder / f"{turn:06d}.json").write_text(json.dumps(record, separators=(",", ":")))
            self.turn = turn
        # Pass a local response to mini-swe-agent's original parser and history.
        finish = "length" if len(output_ids) >= cfg["max_tokens"] else "stop"
        return ModelResponse(model=self.config.model_name, choices=[
            {"index": 0, "finish_reason": finish, "message": {"role": "assistant", "content": reply}}
        ])

    def _calculate_cost(self, response):
        # The local endpoint has no API billing. The agent's step limit still applies.
        return {"cost": 0.0}
