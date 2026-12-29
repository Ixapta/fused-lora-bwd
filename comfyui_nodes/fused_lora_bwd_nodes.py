"""LoRA training nodes. The import needs neither ComfyUI nor PyTorch."""

import importlib
from pathlib import Path

import fused_lora_bwd.dit_lora_adapters as adapters

CATEGORY = "Ixapta/LoRA Training"


def _required(**inputs):
    return classmethod(lambda cls: {"required": inputs})


class IxiLoRABwdModelPatcher:
    """Patches a clone of the model. Reload the model to change the rank.

    A clone may still share its diffusion_model with the original, which is then patched too.
    """

    INPUT_TYPES = _required(
        model=("MODEL",), rank=("INT", {"default": 16}), alpha=("FLOAT", {"default": 16.0}),
        backend_mode=([*adapters.V4BackendMode],))
    RETURN_TYPES = "MODEL", "IXAPTA_LORA_PATCH"
    FUNCTION, CATEGORY = "patch_model", CATEGORY

    def patch_model(self, model, rank, alpha, backend_mode):
        if callable(getattr(model, "clone", None)):
            model = model.clone()
        handle = adapters.patch_lora_training(
            model.model.diffusion_model, rank, alpha, backend_mode=backend_mode)
        return model, handle


class IxiLoRABwdTrainStep:
    """One SGD step on the MSE of diffusion_model(noisy, timestep, context)."""

    INPUT_TYPES = _required(
        patch=("IXAPTA_LORA_PATCH",), noisy=("LATENT",), target=("LATENT",),
        timestep=("FLOAT", {"default": 500.0}), conditioning=("CONDITIONING",),
        learning_rate=("FLOAT", {"default": 1e-4, "step": 1e-6}))
    RETURN_TYPES = "IXAPTA_LORA_PATCH", "FLOAT"
    FUNCTION, CATEGORY = "train_step", CATEGORY
    torch = None

    def train_step(self, patch, noisy, target, timestep, conditioning, learning_rate):
        torch = self.torch or importlib.import_module("torch")
        factors, model = patch.parameters(), patch.model

        def enter(t):
            t = t.to(factors[0].device, getattr(model, "dtype", t.dtype))
            return t.clone() if t.is_inference() else t

        # ComfyUI runs nodes in inference mode, whose tensors autograd cannot use.
        with torch.inference_mode(False), torch.enable_grad():
            for module in model.modules():
                for name, t in [*module.named_parameters(recurse=False)]:
                    if t.is_inference():
                        setattr(module, name, torch.nn.Parameter(t.clone(), t.requires_grad))
                for name, t in [*module.named_buffers(recurse=False)]:
                    if t.is_inference():
                        setattr(module, name, t.clone())
            x, goal, context = map(enter, (noisy["samples"], target["samples"], conditioning[0][0]))
            y = model(x, x.new_full((len(x),), timestep), context)
            loss = ((y.float() - goal.float()) ** 2).mean()
            loss.backward()
            with torch.no_grad():
                for factor in factors:
                    if factor.grad is not None:
                        factor -= learning_rate * factor.grad
                        factor.grad = None
        return patch, float(loss)


class IxiLoRABwdExportSafetensors:
    INPUT_TYPES = _required(
        patch=("IXAPTA_LORA_PATCH",), filename=("STRING", {"default": "ixapta_lora"}),
        adapter_format=([*adapters.AdapterFormat],))
    RETURN_TYPES, OUTPUT_NODE = ("STRING",), True
    FUNCTION, CATEGORY = "export", CATEGORY
    directory = None

    def export(self, patch, filename, adapter_format):
        folder = self.directory or importlib.import_module("folder_paths").get_output_directory()
        path = Path(folder, f"{Path(filename).name}.safetensors")
        adapters.export_lora_safetensors(patch, path, adapter_format)
        return (str(path),)


NODE_CLASS_MAPPINGS = {node.__name__: node for node in (
    IxiLoRABwdModelPatcher, IxiLoRABwdTrainStep, IxiLoRABwdExportSafetensors)}
NODE_DISPLAY_NAME_MAPPINGS = {
    name: name.replace("IxiLoRABwd", "Ixapta LoRA ") for name in NODE_CLASS_MAPPINGS}
