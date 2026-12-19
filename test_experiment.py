import unittest

import experiment as e


class Tests(unittest.TestCase):
    def test_gradients(self):
        x = e.torch.rand(2, 1, 32, 32)
        for model in [e.UNet(), e.UNet(True)]:
            e.objective(model(x), x).backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_masks(self):
        a = e.np.eye(4)
        self.assertEqual(e.metrics(a, a)["Dice"], 1)
        self.assertLess(e.metrics(a, 1 - a)["IoU"], 0.01)
