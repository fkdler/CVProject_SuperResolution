"""Lightweight reconstruction adapters on frozen DRCT features."""

from mindspore import Parameter, float32, nn, ops

from .primitives import PixelShuffle


class RDGHistoryResidual(nn.Cell):
    """Mix features at the same LR coordinate across selected RDG depths."""

    def __init__(self, variant, rdg_layers, channels, width, chunk_tokens):
        super().__init__()
        if variant not in {"static", "dynamic"}:
            raise ValueError("Choose static or dynamic depth fusion")
        if not rdg_layers or tuple(sorted(set(rdg_layers))) != tuple(rdg_layers) or rdg_layers[0] < 1:
            raise ValueError("Use unique increasing one-based RDG indices")
        if width < 1 or chunk_tokens < 1:
            raise ValueError("Use positive projection width and chunk size")
        self.rdg_layers = tuple(rdg_layers)
        self.dynamic = variant == "dynamic"
        self.chunk_tokens = chunk_tokens
        self.norm = nn.LayerNorm((channels,), epsilon=1e-5)
        self.project = nn.Dense(channels, width)
        self.depth_bias = Parameter(ops.zeros((len(rdg_layers),), float32), name="depth_bias")
        if self.dynamic:
            self.depth_probe = nn.Dense(width, 1, has_bias=False, weight_init="zeros")
        self.activate = nn.LeakyReLU(alpha=0.01)
        self.to_pixels = nn.Dense(width, 48, weight_init="zeros", bias_init="zeros")
        self.shuffle = PixelShuffle(4)

    def project_and_score(self, tokens):
        values = self.project(self.norm(tokens))
        scores = self.depth_bias
        if self.dynamic:
            scores = scores + self.depth_probe(values).squeeze(-1)
        return values, ops.softmax(scores, axis=-1)

    def backbone_features(self, backbone, value):
        return backbone.forward_with_history(value, self.rdg_layers)

    def construct(self, features):
        batch, height, width, depths, channels = features.shape
        tokens = features.reshape((batch, height * width, depths, channels))
        outputs = []
        for start in range(0, height * width, self.chunk_tokens):
            values, weights = self.project_and_score(tokens[:, start:start + self.chunk_tokens])
            fused = (values * weights.expand_dims(-1)).sum(axis=-2)
            outputs.append(self.to_pixels(self.activate(fused)))
        pixels = ops.concat(outputs, axis=1) if len(outputs) > 1 else outputs[0]
        return self.shuffle(ops.transpose(pixels.reshape((batch, height, width, 48)), (0, 3, 1, 2)))


def build_feature_adapter(settings, variant, backbone):
    """Recreate a head from the frozen plan and its backbone dimensions."""
    kind = settings["kind"]
    if kind == "rdg_history":
        head = RDGHistoryResidual(variant, settings["rdg_layers"], backbone.embed_dim,
                                  settings["width"], settings["chunk_tokens"])
        if head.rdg_layers[-1] > backbone.num_layers:
            raise ValueError("RDG history index exceeds the backbone depth")
        return head
    if kind == "pointwise_retrieval":
        from .pointwise_retrieval import PointwiseTextureResidual

        options = {key: value for key, value in settings.items() if key != "kind"}
        return PointwiseTextureResidual(variant, **options)
    if kind == "fiper":
        from .fiper import FIPERResidual

        return FIPERResidual(variant, settings["width"], backbone.conv_backend)
    raise ValueError(f"Unknown reconstruction adapter: {kind}")


class DRCTWithFeatureAdapter(nn.Cell):
    def __init__(self, backbone, adapter):
        super().__init__(auto_prefix=False)
        self.backbone = backbone
        self.adapter = adapter

    def construct(self, value):
        prediction, _ = self.predict_with_baseline(value)
        return prediction

    def predict_with_baseline(self, value):
        base, features = self.adapter.backbone_features(self.backbone, value)
        return base + self.adapter(features), base
