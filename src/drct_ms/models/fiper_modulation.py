"""Modulate the official DRCT-L HR features with a zero-readout periodic branch."""

from mindspore import Tensor, nn, ops

from .drct import Upsample, conv2d
from .fiper_reconstruction import BasisStage, _conv, fold_quadrants, periodic_basis, sample_basis


class PeriodicModulation(nn.Cell):
    """Keep both original sawtooth scales and project their periodic features to U."""

    def __init__(self, width, heads, window, basis_channels, frequencies, chunk_rows, backend):
        super().__init__()
        self.frequencies = tuple(frequencies)
        self.chunk_rows = chunk_rows
        self.basis_embed = _conv(64, width, 1, backend)
        self.basis_full = BasisStage(width, heads, window, 64, basis_channels, backend)
        self.fold_projection = _conv(4 * width, width, 1, backend)
        self.fold_norm = nn.LayerNorm((width,), epsilon=1e-5)
        self.basis_half = BasisStage(width, heads, window, 32, basis_channels, backend)
        # MatmulConv2d initializes weight and bias to zero.
        self.readout = conv2d(4 * basis_channels * len(self.frequencies), 64, 1, backend)

    def basis_maps(self, lr):
        full, fine = self.basis_full(self.basis_embed(lr))
        folded = self.fold_projection(fold_quadrants(full))
        folded = ops.transpose(self.fold_norm(ops.transpose(folded, (0, 2, 3, 1))), (0, 3, 1, 2))
        _, coarse = self.basis_half(folded)
        return fine, coarse

    def construct(self, lr, hr):
        fine, coarse = self.basis_maps(lr)
        h, w = hr.shape[2:]
        if self.training and lr.shape[2:] == (64, 64) and (h, w) == (256, 256):
            # The audited crop samples exactly at integer centers in both maps.
            basis = periodic_basis((fine, ops.tile(coarse, (1, 1, 2, 2))), self.frequencies)
            return hr + hr * self.readout(basis)
        pieces = []
        for start in range(0, h, self.chunk_rows):
            stop = min(h, start + self.chunk_rows)
            sampled = (sample_basis(fine, h, w, 1, start, stop), sample_basis(coarse, h, w, 2, start, stop))
            block = hr[:, :, start:stop, :]
            pieces.append(block + block * self.readout(periodic_basis(sampled, self.frequencies)))
        return ops.concat(tuple(pieces), axis=2) if len(pieces) > 1 else pieces[0]


class OfficialReconstruction(nn.Cell):
    """An independent copy of the official path from the body residual to RGB."""

    def __init__(self, official, backend):
        super().__init__()
        self.conv_before_upsample = nn.SequentialCell([
            conv2d(180, 64, 3, backend), nn.LeakyReLU(alpha=0.01)
        ])
        self.upsample = Upsample(4, 64, backend)
        self.conv_last = conv2d(64, 3, 3, backend)
        self.mean = official.mean
        self.img_range = official.img_range
        for target, source in (
            (self.conv_before_upsample[0], official.conv_before_upsample[0]),
            (self.upsample[0], official.upsample[0]),
            (self.upsample[2], official.upsample[2]),
            (self.conv_last, official.conv_last),
        ):
            target.weight.set_data(Tensor(source.weight.asnumpy().copy(), source.weight.dtype))
            target.bias.set_data(Tensor(source.bias.asnumpy().copy(), source.bias.dtype))
        self.conv_last.weight.requires_grad = False
        self.conv_last.bias.requires_grad = False

    def rgb(self, body, modulation=None):
        lr = self.conv_before_upsample(body)
        hr = self.upsample(lr)
        if modulation is not None:
            hr = modulation(lr, hr)
        # Keep the official convolution's shape and arithmetic at zero readout.
        return self.conv_last(hr) / self.img_range + ops.cast(self.mean, body.dtype)

    def construct(self, body):
        return self.rgb(body)
