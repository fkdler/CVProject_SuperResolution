"""Parameter-matched residual mixing at the first RDG dense feature."""

import mindspore as ms
from mindspore import Parameter, nn, ops
from mindspore.common.initializer import Zero, initializer


RDG_MIX_INDEX = 8
RDG_MIX_MODES = ("none", "channel", "spatial")
NEIGHBORS = ((0, 0), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1), (2, 2))


class RDGLocalMix(nn.Cell):
    def __init__(self, mode):
        super().__init__()
        if mode not in RDG_MIX_MODES[1:]:
            raise ValueError("Expected channel or spatial RDG mixing")
        self.mode = mode
        shape = (4, 8, 8) if mode == "channel" else (32, 8)
        self.weight = Parameter(initializer(Zero(), shape, ms.float32), name="weight")
        self.measure = False
        self.relative_rms = None

    def correction(self, feature):
        batch, channels, height, width = feature.shape
        if self.mode == "channel":
            groups = feature.reshape((batch, 4, 8, height * width))
            tokens = ops.transpose(groups, (1, 0, 3, 2)).reshape((4, batch * height * width, 8))
            mixed = ops.bmm(tokens, self.weight).reshape((4, batch, height * width, 8))
            return ops.transpose(mixed, (1, 0, 3, 2)).reshape(feature.shape)

        # Reflect one pixel at each side, with no center coefficient in the residual.
        rows = ops.concat((feature[:, :, 1:2, :], feature, feature[:, :, -2:-1, :]), axis=2)
        padded = ops.concat((rows[:, :, :, 1:2], rows, rows[:, :, :, -2:-1]), axis=3)
        neighbors = ops.stack(tuple(padded[:, :, y:y + height, x:x + width] for y, x in NEIGHBORS), axis=2)
        return ops.sum(neighbors * self.weight.reshape((1, channels, 8, 1, 1)), dim=2)

    def construct(self, feature):
        delta = self.correction(feature)
        if self.measure:
            # Evaluation-only, single-forward measurement on the actual padded feature.
            before = ops.mean(ops.square(feature))
            change = ops.mean(ops.square(delta))
            self.relative_rms = float(ops.sqrt(change / ops.maximum(before, 1e-30)).asnumpy())
        return feature + delta
