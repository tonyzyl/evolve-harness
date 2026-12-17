"""Isolated side of the optional Torch fit protocol. NOTHING this process returns is trusted.

One process is bound to one phase/device. Its copy of the parameters is disposable. The
only training-to-inference channel is the host-owned, bounded flat FP32 parameter state.
"""

import json
import os
from pathlib import Path
import sys

class OverParameterCap(ValueError):
    pass


def main(send):
    import numpy as np
    import torch
    from safetensors.numpy import load_file, save

    def publish(tensors):
        # The only writable host mount is a precreated file, never a guest-owned directory.
        Path("/return").write_bytes(save(tensors))

    device = torch.device(sys.argv[1])
    if device.type == "cuda":
        torch.zeros(
            1, device=device
        )  # configuration/driver failure is infrastructure, not model invalidity
    torch.set_num_threads(1)
    send(ready=True)
    sys.path.insert(0, "/candidate")
    import importlib

    ops = None
    for line in sys.stdin:
        req = json.loads(line)
        op = req["op"]
        if op == "init":
            torch.manual_seed(req["seed"])
            ops = importlib.import_module("pipeline")
            model = ops.build_model().to(device)
            params = sorted(model.named_parameters(), key=lambda p: p[0])
            if not params or any(
                p.dtype != torch.float32 or not p.requires_grad for _, p in params
            ):
                raise ValueError("All persistent parameters must be trainable FP32")
            if set(model.state_dict()) - {
                k for k, _ in model.named_parameters(remove_duplicate=False)
            }:
                raise ValueError(
                    "Persistent non-parameter state is not supported; rebuild derived buffers at initialization"
                )
            if sum(p.numel() for _, p in params) > req["cap"]:
                raise OverParameterCap("Model is over the parameter cap")
            schema = [[k, list(p.shape)] for k, p in params]
            if req["initial"]:
                publish(
                    {
                        "flat": np.concatenate(
                            [p.detach().flatten().cpu().numpy() for _, p in params]
                        )
                    }
                )
            generator = torch.Generator(device=device).manual_seed(req["seed"] + 1000 * req["rank"])
            send(schema=schema, optimizer=ops.optimizer_spec())
        elif op == "load":
            # Read weights, never receive a reference to a host parameter or optimizer object.
            flat = torch.from_numpy(np.fromfile("/state/weights.f32", dtype="<f4")).to(device)
            with torch.no_grad():
                offset = 0
                for _, p in params:
                    p.copy_(flat[offset : offset + p.numel()].view_as(p))
                    p.grad = None
                    offset += p.numel()
                if offset != flat.numel():
                    raise ValueError("Incorrect state size")
            del flat
            model.train(req["training"])
            send(ok=True)
        elif op == "grad":
            case = load_file("/in/case.st")
            loss = ops.loss(model, case, generator, req["context"])
            if loss.ndim or not torch.isfinite(loss):
                raise ValueError("Expected one finite scalar loss")
            loss.backward()
            send(ok=True)
        elif op == "finish":
            flat = torch.cat(
                [
                    p.grad.detach().flatten() if p.grad is not None else p.new_zeros(p.numel())
                    for _, p in params
                ]
            )
            publish({"flat": flat.cpu().numpy()})
            send(lr=float(ops.learning_rate(req["step"], req["steps"])))
        elif op == "predict":
            with torch.no_grad():
                result = ops.predict(model, load_file("/in/case.st"))
            publish({k: v.detach().cpu().contiguous().numpy() for k, v in result.items()})
            send(ok=True)
        else:
            raise ValueError("Unknown host operation")


if __name__ == "__main__":
    # Only redirect descriptors in the disposable executable, never on module import.
    with os.fdopen(os.dup(1), "w", buffering=1) as reply:
        os.dup2(2, 1)

        def send(**values):
            reply.write(json.dumps(values, allow_nan=False, separators=(",", ":")) + "\n")

        try:
            main(send)
        except Exception as error:
            # No arbitrary logs or exception messages in feedback. The host owns validity and scoring.
            send(rejected=type(error).__name__)
            raise SystemExit(2)
