"""Built-in preprocessing values against their references and hand-computed layouts."""

import importlib.util
import unittest

import numpy as np
from PIL import Image

from opennpu_quant.models.preprocess import preprocess
from opennpu_quant.models.spec import ModelSpec


def gradient(width, height):
    """An RGB image whose channels all vary, so resampling and crops show."""
    y, x = np.mgrid[0:height, 0:width]
    pixels = np.stack(
        ((x * 7 + y * 3) % 256, (x * 2 + y * 11) % 256, (x * 13 + y * 5) % 256),
        axis=-1,
    ).astype(np.uint8)
    return Image.fromarray(pixels, "RGB")


def solid(width, height, rgb):
    return Image.new("RGB", (width, height), tuple(rgb))


class PreprocessReferenceTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("torchvision"), "torchvision is not installed"
    )
    def test_center_crop_matches_torchvision(self):
        # 301x203 resizes to 379x256 (torchvision truncates the long side) and
        # crops from x = round(77.5) = 78, so both rounding choices show.
        from torchvision import transforms

        for name in ("resnet18", "efficientnet_b0", "inception_v3"):
            settings = ModelSpec.load(name).recipe["preprocess"]
            mode = transforms.InterpolationMode[settings["interpolation"].upper()]
            reference = transforms.Compose(
                [
                    transforms.Resize(settings["resize"], interpolation=mode),
                    transforms.CenterCrop(settings["crop"]),
                    transforms.ToTensor(),
                    transforms.Normalize(settings["mean"], settings["std"]),
                ]
            )
            for size in ((301, 203), (203, 301), (500, 375)):
                with self.subTest(model=name, size=size):
                    image = gradient(*size)
                    actual, meta = preprocess(image, settings)
                    expected = reference(image).numpy()[None]
                    self.assertEqual(expected.shape, actual.shape)
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
                    self.assertEqual(list(size), meta["original_size"])

    def test_letterbox_places_the_image_between_rounded_pads(self):
        settings = dict(kind="letterbox", size=64, pad_value=114)
        pad = np.float32(114) / np.float32(255)
        # No resize: (64 - 41) / 2 = 11.5 rows split as round(11.4) = 11 above and
        # round(11.6) = 12 below, so the image starts on row 11.
        image = gradient(64, 41)
        actual, meta = preprocess(image, settings)
        self.assertEqual((1, 3, 64, 64), actual.shape)
        self.assertEqual(
            dict(original_size=[64, 41], scale=[1.0, 1.0], pad=[0, 11]), meta
        )
        pixels = np.asarray(image, np.float32).transpose(2, 0, 1) / np.float32(255)
        np.testing.assert_array_equal(pixels, actual[0, :, 11:52])
        self.assertTrue((actual[0, :, :11] == pad).all())
        self.assertTrue((actual[0, :, 52:] == pad).all())
        # The same split for columns: 11 on the left and 12 on the right.
        image = gradient(41, 64)
        actual, meta = preprocess(image, settings)
        self.assertEqual(
            dict(original_size=[41, 64], scale=[1.0, 1.0], pad=[11, 0]), meta
        )
        pixels = np.asarray(image, np.float32).transpose(2, 0, 1) / np.float32(255)
        np.testing.assert_array_equal(pixels, actual[0, :, :, 11:52])
        self.assertTrue((actual[0, :, :, :11] == pad).all())
        self.assertTrue((actual[0, :, :, 52:] == pad).all())
        # Downscale: ratio 0.64 gives 64x32 and 16 rows of padding on each side.
        image = gradient(100, 50)
        actual, meta = preprocess(image, settings)
        self.assertEqual(
            dict(original_size=[100, 50], scale=[0.64, 0.64], pad=[0, 16]), meta
        )
        import cv2

        resized = cv2.resize(
            np.asarray(image), (64, 32), interpolation=cv2.INTER_LINEAR
        )
        np.testing.assert_array_equal(
            resized.transpose(2, 0, 1) / np.float32(255), actual[0, :, 16:48]
        )
        self.assertTrue((actual[0, :, :16] == pad).all())
        self.assertTrue((actual[0, :, 48:] == pad).all())

    def test_bgr_mean_subtracts_the_mean_from_bgr_channels(self):
        # RetinaFace takes BGR channels minus (104, 117, 123), channels first.
        settings = ModelSpec.load("retinaface_mnet025_640").recipe["preprocess"]
        actual, _ = preprocess(solid(50, 30, (10, 100, 200)), settings)
        self.assertEqual((1, 3, 640, 640), actual.shape)
        self.assertEqual(np.float32, actual.dtype)
        for channel, value in enumerate((200 - 104, 100 - 117, 10 - 123)):
            self.assertTrue((actual[0, channel] == value).all())

    def test_uint8_resize_keeps_rgb_channels_last(self):
        settings = ModelSpec.load("ssd_mobilenet_v2_320").recipe["preprocess"]
        actual, _ = preprocess(solid(50, 30, (10, 100, 200)), settings, "NHWC")
        self.assertEqual((1, 320, 320, 3), actual.shape)
        self.assertEqual(np.uint8, actual.dtype)
        self.assertTrue((actual[0] == np.asarray([10, 100, 200], np.uint8)).all())

    def test_longer_side_pad_rounds_the_valid_size_and_pads_with_zero(self):
        settings = dict(
            kind="longer_side_pad", size=65, mean=[127.5] * 3, std=[127.5] * 3
        )
        # Ratio 0.65: 100x55 becomes 65x35.75, rounded to 65x36.
        actual, meta = preprocess(solid(100, 55, (255, 0, 51)), settings)
        self.assertEqual((65, 36), meta["valid_size"])
        self.assertEqual((1, 3, 65, 65), actual.shape)
        np.testing.assert_allclose(
            actual[0, :, :36, :65].reshape(3, -1).mean(axis=1),
            [1.0, -1.0, -0.6],
            atol=1e-6,
        )
        self.assertTrue((actual[0, :, 36:] == 0).all())


if __name__ == "__main__":
    unittest.main()
