import unittest

import torch

from simlearner3d.models.RAFTStereo.core.extractor import MultiBasicEncoder


class TestMultiBasicEncoder(unittest.TestCase):
    def test_input_channels(self):
        for input_dim in (None, 1, 4):
            with self.subTest(input_dim=input_dim):
                kwargs = {} if input_dim is None else {"input_dim": input_dim}
                channels = 3 if input_dim is None else input_dim
                encoder = MultiBasicEncoder(output_dim=[[8, 8, 8]], norm_fn="none", **kwargs).eval()

                with torch.no_grad():
                    outputs, features = encoder(
                        torch.randn(2, channels, 32, 32), dual_inp=True, num_layers=1
                    )

                self.assertEqual(outputs[0].shape, (1, 8, 4, 4))
                self.assertEqual(features.shape, (2, 128, 4, 4))
