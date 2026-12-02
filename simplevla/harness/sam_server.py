"""RPent SAM3 service with a bounded multi-candidate RPC."""

import argparse
import base64
import os

import numpy as np

from rpent.robots.components.sam3_server import Sam3Facade, _encode_mask_png


class MultiSamFacade(Sam3Facade):
    def _register_rpc(self):
        super()._register_rpc()
        self._rpc["sam3.segment_all"] = self.segment_all
        self._readonly_methods.add("sam3.segment_all")

    def segment_all(self, image_base64: str, targets: list[str]):
        if not isinstance(targets, list) or not 1 <= len(targets) <= 3:
            raise ValueError("expected 1–3 text descriptions")
        if any(not isinstance(target, str) or not 1 <= len(target.strip()) <= 120
               for target in targets):
            raise ValueError("invalid text description")
        image_bytes = base64.b64decode(image_base64, validate=True)
        results = []
        with self._lock, self._inference_context():
            state = self._state_for_image(image_bytes)
            for target in targets:
                output = self._processor.set_text_prompt(prompt=target, state=state)
                scores = output["scores"].detach().float().cpu().numpy().reshape(-1)
                masks = output["masks"].detach().cpu().numpy()
                candidates = []
                for index in np.argsort(-scores, kind="stable"):
                    if len(candidates) >= 6:
                        break
                    score = float(scores[index])
                    mask = np.asarray(masks[index]).reshape(masks.shape[-2:]) > 0
                    if np.isfinite(score) and score >= 0.1 and mask.any():
                        candidates.append({"score": score, "mask": _encode_mask_png(mask)})
                results.append(candidates)
        return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=os.getenv("SAM3_CHECKPOINT_PATH"))
    parser.add_argument("--port", type=int, default=8114)
    args = parser.parse_args()
    if not args.checkpoint:
        parser.error("--checkpoint or SAM3_CHECKPOINT_PATH is required")
    MultiSamFacade(args.checkpoint).serve(
        transport="http", host="127.0.0.1", port=args.port
    )


if __name__ == "__main__":
    main()
