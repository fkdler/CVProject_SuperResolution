"""Explicit FP32 cross-correlation via spatial slices and GEMM.

Same OIHW weights/bias and zero padding as nn.Conv2d, stride=1/group=1.
Supports full and row-chunked patch materialization with the same parameters.
"""

import mindspore as ms
from mindspore import nn, ops, Parameter


CHUNKED_PATCH_BYTES = 512 * 1024**2


class MatmulConv2d(nn.Cell):
    def __init__(self, in_channels, out_channels, kernel_size, max_patch_bytes=0):
        super().__init__()
        self.kernel_size = kernel_size
        self.out_channels = out_channels
        self.in_channels = in_channels
        self.max_patch_bytes = max_patch_bytes
        padding = kernel_size // 2
        self.pad = ops.Pad(((0, 0), (0, 0), (padding, padding), (padding, padding)))
        self.weight = Parameter(ops.zeros((out_channels, in_channels, kernel_size, kernel_size), ms.float32), name="weight")
        self.bias = Parameter(ops.zeros((out_channels,), ms.float32), name="bias")

    def _project_rows(self, padded, weight, start, stop, b, c, w):
        k = self.kernel_size
        pieces = ()
        for row in range(self.kernel_size):
            for col in range(self.kernel_size):
                pieces += (padded[:, :, start + row:stop + row, col:col + w],)
        # [B,C,K*K,H,W] -> [B,H,W,C,K*K], matching OIHW flatten order.
        stacked = ops.stack(pieces, axis=2)
        patches = ops.transpose(stacked, (0, 3, 4, 1, 2)).reshape((-1, c * k * k))
        y = ops.matmul(patches, weight) + self.bias
        return y.reshape((b, stop - start, w, self.out_channels))

    def construct(self, x):
        b, c, h, w = x.shape
        k = self.kernel_size
        weight = ops.transpose(self.weight.reshape((self.out_channels, c * k * k)), (1, 0))
        if k == 1:
            patches = ops.transpose(x, (0, 2, 3, 1)).reshape((-1, c))
            y = (ops.matmul(patches, weight) + self.bias).reshape((b, h, w, self.out_channels))
        else:
            padded = self.pad(x)
            rows = h
            if self.max_patch_bytes:
                row_bytes = b * w * c * k * k * 4  # FP32 patch elements
                rows = max(1, min(h, self.max_patch_bytes // row_bytes))
            if rows == h:
                y = self._project_rows(padded, weight, 0, h, b, c, w)
            else:
                chunks = ()
                for start in range(0, h, rows):
                    stop = min(start + rows, h)
                    chunks += (self._project_rows(padded, weight, start, stop, b, c, w),)
                y = ops.concat(chunks, 1)
        return ops.transpose(y, (0, 3, 1, 2))
