import unittest
from unittest.mock import patch

import numpy as np

from simlearner3d.processing.datamodule.hdf5 import HDF5StereoDataModule
from simlearner3d.utils.utils import Data


class TestHDF5Channels(unittest.TestCase):
    def test_datamodule_passes_input_channels_to_dataset(self):
        for channels in (None, 1):
            for image_shape in ((8, 8), (1, 8, 8)):
                with self.subTest(channels=channels, image_shape=image_shape):
                    kwargs = {} if channels is None else {"nb_channels": channels}
                    module = HDF5StereoDataModule(
                        data_dir=None,
                        split_csv_path=None,
                        hdf5_file_path="unused",
                        transforms={},
                        **kwargs,
                    )
                    dataset = module.dataset
                    dataset._samples_hdf5_paths = ["train/sample"]
                    sample = Data(
                        _left=np.ones(image_shape, dtype=np.uint8),
                        _right=np.ones(image_shape, dtype=np.uint8),
                        _disp=np.zeros((8, 8), dtype=np.float32),
                        _masq=np.ones((8, 8), dtype=np.uint8),
                    )
                    with patch.object(dataset, "_get_data", return_value=sample):
                        left, right, _, _ = dataset[0]

                    expected_shape = (3 if channels is None else channels, 8, 8)
                    self.assertEqual(left.shape, expected_shape)
                    self.assertEqual(right.shape, expected_shape)
