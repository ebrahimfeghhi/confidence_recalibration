"""Rank-8 adapters over native Haiku [input, output] triangle matrices."""

import math

import torch

RANK = 8
ALPHA = 8
ADAM_SETTINGS = {"betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 1e-8}
POSE_PAE = {
    "confidence.distogramFeatProject": (9984,),
    "confidence.distanceFeatProject": (256,),
    "confidence.paeLogitsLnScale": (256,),
    "confidence.paeLogitsLnOffset": (256,),
    "confidence.paeLogits": (16384,),
}
TRIANGLES = {
    f"confidence.blocks.{block}.triangleMultiplication{direction}.{name}": (256, output)
    for block in (1, 2, 3)
    for direction in ("Incoming", "Outgoing")
    for name, output in (("projection", 512), ("gate", 512),
                         ("outputProjection", 256), ("gatingLinear", 256))
}
SHAPES = {**TRIANGLES, **POSE_PAE}


class TriangleAdapters:
    peak_rates = (1e-3, 1e-4)

    def __init__(self, effective, gradient, layout):
        sizes = {name: math.prod(shape) for name, shape in SHAPES.items()}
        if len(layout) != len(sizes) or dict(layout) != sizes:
            raise ValueError(f"Unexpected native parameter layout: {layout}")
        self.effective = effective.requires_grad_(False)
        self.gradient = gradient
        self.adapters = {}
        self.native = {}
        self.base = {}
        self.views = {}
        generator = torch.Generator(device=effective.device).manual_seed(20261214)
        chunks = [count for _, count in layout]
        for (name, _), weight, grad in zip(
            layout, effective.split(chunks), gradient.split(chunks), strict=True
        ):
            shape = SHAPES[name]
            self.views[name] = weight.view(shape), grad.view(shape)
            if name in TRIANGLES:
                self.base[name] = weight.detach().clone().view(shape)
                fan_in, fan_out = shape
                a = weight.new_empty((fan_in, RANK))
                a.uniform_(-1 / math.sqrt(fan_in), 1 / math.sqrt(fan_in), generator=generator)
                self.adapters[name] = torch.nn.Parameter(a), torch.nn.Parameter(
                    weight.new_zeros((RANK, fan_out))
                )
            else:
                self.native[name] = torch.nn.Parameter(weight.detach().clone())
        self.lora_parameters = [p for pair in self.adapters.values() for p in pair]
        self.native_parameters = list(self.native.values())
        self.parameters = self.lora_parameters + self.native_parameters
        if [sum(p.numel() for p in group) for group in (self.lora_parameters, self.native_parameters)] != [
            122880, 27136
        ]:
            raise ValueError("Expected exactly 150,016 trainable parameters")

    @torch.no_grad()
    def materialize(self):
        for name, (a, b) in self.adapters.items():
            self.views[name][0].copy_(self.base[name]).addmm_(a, b, alpha=ALPHA / RANK)
        for name, parameter in self.native.items():
            self.views[name][0].copy_(parameter)
        self.gradient.zero_()

    @torch.no_grad()
    def project_gradient(self):
        for name, (a, b) in self.adapters.items():
            g = self.views[name][1]
            a.grad = (g @ b.T) * (ALPHA / RANK)
            b.grad = (a.T @ g) * (ALPHA / RANK)
        for name, parameter in self.native.items():
            parameter.grad = self.views[name][1]

    def optimizer(self):
        return torch.optim.Adam(
            [{"params": self.lora_parameters, "lr": self.peak_rates[0]},
             {"params": self.native_parameters, "lr": self.peak_rates[1]}],
            fused=self.effective.is_cuda, **ADAM_SETTINGS,
        )


class FullHeadParameters:
    """Optimize the native full PAE parameter buffer directly."""

    peak_rates = (1e-4,)

    def __init__(self, effective, gradient, layout):
        self.parameters = [effective]
        self.gradient = gradient
        self.layout = layout

    def materialize(self):
        self.gradient.zero_()

    def project_gradient(self):
        self.parameters[0].grad = self.gradient

    def optimizer(self):
        weights = self.parameters[0]
        return torch.optim.Adam(self.parameters, lr=self.peak_rates[0],
                                fused=weights.is_cuda, **ADAM_SETTINGS)
