"""Native H1 stochastic calls, with raw vLLM tokens captured before tool parsing."""
import gzip
import json
import math
from pathlib import Path

from simplevla.harness_v4.planner import Planner, QwenClient
from x_harness.core.errors import InfrastructureError


class SamplingClient(QwenClient):
    def __init__(self, *args, sampling, capture, **kwargs):
        super().__init__(*args, **kwargs)
        self.sampling, self.capture = sampling, capture
        self.context, self.images = None, []

    def request(self, *args):
        url, headers, body = super().request(*args)
        body.update(temperature=self.sampling["temperature"], top_p=1.0, top_k=-1,
                    min_p=0.0, repetition_penalty=1.0, presence_penalty=0.0, frequency_penalty=0.0,
                    seed=self.sampling["sample_seed"] + 1000003 * self.calls,
                    return_token_ids=True, return_prompt_text=True, logprobs=True, top_logprobs=0)
        self.request_seed = body["seed"]
        return url, headers, body

    def parse(self, data):
        choice = (data.get("choices") or [{}])[0]
        prompt = data.get("prompt_token_ids")
        tokens = choice.get("token_ids")
        logs = (choice.get("logprobs") or {}).get("content")
        if not prompt or not tokens or logs is None or len(logs) != len(tokens):
            raise InfrastructureError("vLLM did not return aligned prompt/response token IDs and logprobs")
        logprobs = [item["logprob"] for item in logs]
        if not all(math.isfinite(p) for p in logprobs):
            raise InfrastructureError("nonfinite behavior logprob")
        self.capture({"turn": self.calls - 1, "policy_version": self.sampling["policy_version"],
                      "sample_seed": self.sampling["sample_seed"], "request_seed": self.request_seed,
                      "temperature": self.sampling["temperature"], "top_p": 1.0, "top_k": -1,
                      "context": self.context, "images": self.images,
                      "prompt_text": data.get("prompt_text"), "prompt_ids": prompt,
                      "response_ids": tokens, "response_logprobs": logprobs,
                      "response_mask": [1] * len(tokens), "message": choice.get("message"),
                      "finish_reason": choice.get("finish_reason")})
        # A malformed native function call is still an action sampled by the policy.
        # Its original tokens above must remain available for negative-advantage RL.
        return super().parse(data)


class SamplingPlanner(Planner):
    def __init__(self, model, url, sampling, output, resources):
        self.profile = "h1"
        self.output = Path(output)
        stream = resources.enter_context(gzip.open(self.output / "generations.jsonl.gz", "wt"))

        def capture(row):
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()

        self.client = SamplingClient(model, api="chat", base_url=url, api_key="EMPTY",
                                     max_tokens=768, max_images=6, retries=0, profile="h1",
                                     sampling=sampling, capture=capture)

    def generate(self, context, images, timeout):
        self.client.context = context
        self.client.images = [{"label": label, "path": str(path.resolve())} for label, path in images]
        return super().generate(context, images, timeout)
