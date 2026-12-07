"""Integer-coordinate FIPER reconstruction for the audited Stage A crop."""

from mindspore import ops

from .fiper_reconstruction import FIPERDirectHead, combine_features, periodic_basis


class FIPERStageATrainingHead(FIPERDirectHead):
    def decode_rows(self, hr, fields, start, stop):
        full, half = fields
        if (
            self.training and self.chunk_rows == 0
            and hr.shape[2:] == (256, 256) and start == 0 and stop == 256
            and full.shape[2:] == (256, 256) and half.shape[2:] == (128, 128)
        ):
            # At these pixel centers the only nonzero cubic tap is the center.
            # The second sawtooth band wraps to the same 128×128 map in each quadrant.
            sampled = (full, ops.tile(half, (1, 1, 2, 2)))
            coefficients = self.to_coefficients(hr[:, :, start:stop, :])
            features = combine_features(coefficients, periodic_basis(sampled, self.frequencies), self.product)
            rgb = self.to_rgb(self.activate(self.project(features)))
            return rgb[:, :, start:stop, :]
        return super().decode_rows(hr, fields, start, stop)
