"""The view painter's feed-forward runs one view at a time (0.5.3): every block that can chunk is set to chunk size 1
along dim 0, and blocks that cannot are left alone."""
import unittest

from model_maker.paint import chunk_feed_forward_per_view


class Block:
    def __init__(self):
        self.calls = []

    def set_chunk_feed_forward(self, chunk_size, dim):
        self.calls.append((chunk_size, dim))


class Plain:
    pass


class Unet:
    def __init__(self, blocks):
        self.blocks = blocks

    def modules(self):
        return iter(self.blocks)


class FeedForwardTests(unittest.TestCase):
    def test_every_chunking_block_runs_one_view_at_a_time(self):
        blocks = [Block(), Plain(), Block()]
        chunk_feed_forward_per_view(Unet(blocks))
        self.assertEqual(blocks[0].calls, [(1, 0)])
        self.assertEqual(blocks[2].calls, [(1, 0)])
        self.assertFalse(hasattr(blocks[1], "calls"))


if __name__ == "__main__":
    unittest.main()
