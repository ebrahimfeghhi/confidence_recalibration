"""Adapt the native Protenix confidence head to our cached PyTorch inputs."""

import ctypes


def native_single_inputs(torch_inputs):
    import torch

    if torch_inputs.ndim != 2 or torch_inputs.shape[1] != 449:
        raise ValueError("Expected cached Protenix-v2 atom embedding and 65 MSA features")
    atom_embed, residue_type, profile, deletion = torch_inputs.split((384, 32, 32, 1), dim=1)
    if torch.any(profile[:, 21:31]):
        raise ValueError("The native protein-only adapter cannot represent these residue features")
    native_profile = profile.new_zeros((len(profile), 31))
    native_profile[:, :21] = profile[:, :21]
    native_profile[:, 21] = profile[:, 31]
    return torch.cat((residue_type[:, :31], native_profile, deletion, atom_embed), dim=1).contiguous()


class NativeCachedPAE:
    def __init__(self, library_path, bundle, named, stream, *, train_full=False, pose_readout_first_transition=False):
        if pose_readout_first_transition and not train_full:
            raise ValueError("Pose/readout training requires the native training kernels")
        self.pose_readout_first_transition = pose_readout_first_transition
        self.library = library = ctypes.CDLL(str(library_path))
        if train_full:
            library.confidence_train_full_head.argtypes = [ctypes.c_int]
            library.confidence_train_full_head.restype = None
            library.confidence_train_full_head(1)
        if pose_readout_first_transition:
            library.confidence_train_pose_readout_first_transition.argtypes = [ctypes.c_int]
            library.confidence_train_pose_readout_first_transition.restype = None
            library.confidence_train_pose_readout_first_transition(1)
        library.confidence_init.argtypes = [ctypes.c_char_p, ctypes.c_void_p, ctypes.c_int]
        library.confidence_init.restype = None
        library.confidence_dimensions.argtypes = [ctypes.POINTER(ctypes.c_int)]
        library.confidence_dimensions.restype = None
        library.confidence_param_size.argtypes = [ctypes.c_int]
        library.confidence_param_size.restype = ctypes.c_size_t
        library.confidence_set_pose_pae.argtypes = [ctypes.c_void_p] * 5
        library.confidence_set_pose_pae.restype = None
        library.confidence_pae.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int, ctypes.c_void_p]
        library.confidence_pae.restype = None
        library.confidence_init(str(bundle).encode(), stream.cuda_stream, 1)
        if hasattr(library, "confidence_set_evaluation"):
            library.confidence_set_evaluation.argtypes = [ctypes.c_int]
            library.confidence_set_evaluation.restype = None
            self.set_evaluation(not train_full)
        dimensions = (ctypes.c_int * 4)()
        library.confidence_dimensions(dimensions)
        self.dimensions = tuple(dimensions)

        if not isinstance(named, dict):
            named = dict(named.named_parameters())
        weights = (
            named["linear_no_bias_d.weight"].T.contiguous(),
            named["linear_no_bias_d_wo_onehot.weight"].contiguous(),
            named["pae_ln.weight"].contiguous(),
            named["pae_ln.bias"].contiguous(),
            named["linear_no_bias_pae.weight"].T.contiguous(),
        )
        if any(weight.element_size() != 4 or weight.numel() != library.confidence_param_size(index)
               for index, weight in enumerate(weights)):
            raise ValueError("PyTorch and native trainable tensor dimensions differ")
        weights = tuple(weight.to(device=stream.device) for weight in weights)
        library.confidence_set_pose_pae(*(weight.data_ptr() for weight in weights))
        stream.synchronize()
        self.cached_batch = None

    def set_evaluation(self, enabled):
        self.library.confidence_set_evaluation(enabled)

    def bind_training(self, device):
        import torch

        library = self.library
        library.confidence_training_size.restype = ctypes.c_size_t
        library.confidence_training_tensors.restype = ctypes.c_size_t
        library.confidence_training_tensor_name.argtypes = [ctypes.c_size_t]
        library.confidence_training_tensor_name.restype = ctypes.c_char_p
        library.confidence_training_tensor_size.argtypes = [ctypes.c_size_t]
        library.confidence_training_tensor_size.restype = ctypes.c_size_t
        library.confidence_bind_training.argtypes = [ctypes.c_void_p] * 2
        library.confidence_bind_training.restype = None
        library.confidence_train_backward.argtypes = [ctypes.c_void_p] * 6
        library.confidence_train_backward.restype = None
        layout = [(library.confidence_training_tensor_name(index).decode(),
                   library.confidence_training_tensor_size(index))
                  for index in range(library.confidence_training_tensors())]
        size = library.confidence_training_size()
        if self.pose_readout_first_transition:
            expected = {"confidence.distogramFeatProject", "confidence.distanceFeatProject",
                        "confidence.paeLogitsLnScale", "confidence.paeLogitsLnOffset",
                        "confidence.paeLogits",
                        "confidence.blocks.0.pairTransition.inputLayerNormScale",
                        "confidence.blocks.0.pairTransition.inputLayerNormOffset",
                        "confidence.blocks.0.pairTransition.transition1",
                        "confidence.blocks.0.pairTransition.transition2"}
            # CUDA packs the two gated input projections in one native tensor.
            if len(layout) != len(expected) or {name for name, _ in layout} != expected or size != 814_080:
                raise ValueError("The trainable layout must match pose injection, block 0 transition and PAE readout")
        elif len(layout) <= 5:
            raise ValueError("Native full-head training did not bind a complete parameter layout")
        if size != sum(count for _, count in layout):
            raise ValueError("Native parameter layout size differs from the bound buffer")
        weights = torch.nn.Parameter(torch.empty(size, device=device))
        gradient = torch.zeros_like(weights)
        library.confidence_bind_training(weights.data_ptr(), gradient.data_ptr())
        return weights, gradient, layout

    def backward(self, cotangent):
        cotangent = cotangent.contiguous()
        self.library.confidence_train_backward(
            self.pair.data_ptr(), self.single.data_ptr(), self.single_input.data_ptr(),
            self.seq_mask.data_ptr(), self.pair_mask.data_ptr(), cotangent.data_ptr(),
        )

    def __call__(self, head, config, batch, pose):
        import torch

        if self.cached_batch is not batch:
            self.cached_batch = batch
            self.pair = batch["pair"].float().contiguous()
            self.single = batch["single"].contiguous()
            self.single_input = native_single_inputs(batch["s_inputs"])
            dims = (self.pair.shape[-1], self.single.shape[-1], self.single_input.shape[-1])
            if dims != self.dimensions[:3]:
                raise ValueError(f"Cached feature dimensions {dims} differ from the native head")
            self.mask = batch["features"]["distogram_rep_atom_mask"].bool()
            self.tokens = len(batch["features"]["asym_id"])
            if int(self.mask.sum()) != self.tokens:
                raise ValueError("Expected one representative atom per token")
            self.seq_mask = torch.ones(self.tokens, device=pose.device)
            self.pair_mask = torch.ones((self.tokens, self.tokens), device=pose.device)
        beta = pose[0, self.mask].contiguous()
        output = torch.empty((1, self.tokens, self.tokens, self.dimensions[3]), device=pose.device)
        self.library.confidence_pae(
            self.pair.data_ptr(), self.single.data_ptr(), self.single_input.data_ptr(), beta.data_ptr(),
            self.seq_mask.data_ptr(), self.pair_mask.data_ptr(), self.tokens, output.data_ptr(),
        )
        return output
