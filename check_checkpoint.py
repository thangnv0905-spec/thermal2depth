
import torch
import os

path = "checkpoints/best_model_ema.pt"

print("Checkpoint exists:", os.path.exists(path))

ckpt = torch.load(
    path,
    map_location="cpu",
    weights_only=False
)

print("\n========== CHECKPOINT TYPE ==========")
print(type(ckpt))

if isinstance(ckpt, dict):

    print("\n========== CHECKPOINT KEYS ==========")
    for key in ckpt.keys():
        value = ckpt[key]

        if isinstance(value, dict):
            print(f"{key}: dict ({len(value)} items)")
        else:
            print(f"{key}: {value if isinstance(value, (str, int, float, bool)) else type(value)}")

    print("\n========== CONFIG / ARGS ==========")

    for key in ["config", "args", "cfg", "hparams", "hyper_parameters"]:
        if key in ckpt:
            print(f"\n{key}:")
            print(ckpt[key])

    print("\n========== MODEL WEIGHT SHAPES ==========")

    state = ckpt.get(
        "state_dict",
        ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    )

    if isinstance(state, dict):
        for key, value in state.items():
            if torch.is_tensor(value):
                print(key, tuple(value.shape))

                if "proj_in" in key or "proj_out" in key:
                    print("  >>> IMPORTANT TEMPORAL LAYER")
