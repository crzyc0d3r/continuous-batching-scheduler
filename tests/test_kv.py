import unittest

from token_scheduler.kv import PagedKV


class PagedKVTests(unittest.TestCase):
    def test_lazy_allocation_and_atomic_failure(self):
        pool = PagedKV(3, 4)
        self.assertTrue(pool.reserve("a", 1))
        self.assertEqual(pool.used, 1)
        self.assertTrue(pool.reserve("a", 4))
        self.assertEqual(pool.used, 1)
        self.assertTrue(pool.reserve("b", 5))
        before = pool.snapshot()
        self.assertFalse(pool.reserve("a", 5))
        self.assertEqual(pool.snapshot(), before)
        pool.assert_consistent()

    def test_owner_isolation_and_cleared_reallocated_pages(self):
        pool = PagedKV(2, 2)
        pool.reserve("a", 2)
        pool.reserve("b", 2)
        pool.write("a", 0, 123)
        pool.write("b", 0, 456)
        self.assertEqual(pool.read("a", 0), 123)
        self.assertEqual(pool.read("b", 0), 456)
        with self.assertRaises(IndexError):
            pool.read("intruder", 0)
        self.assertEqual(pool.release("a"), (0,))
        pool.reserve("c", 2)
        self.assertEqual(pool.table("c"), (0,))
        with self.assertRaises(RuntimeError):
            pool.read("c", 0)
        self.assertEqual(pool.read("b", 0), 456)
        pool.assert_consistent()

    def test_release_is_idempotent_and_restores_all_capacity(self):
        pool = PagedKV(3, 2)
        pool.reserve("a", 6)
        self.assertEqual(pool.release("a"), (0, 1, 2))
        self.assertEqual(pool.release("a"), ())
        self.assertEqual(pool.used, 0)
        self.assertEqual(pool.snapshot(), {})
        self.assertTrue(pool.reserve("b", 6))
        pool.assert_consistent()

    def test_invalid_positions_and_dimensions(self):
        with self.assertRaises(ValueError):
            PagedKV(0, 2)
        pool = PagedKV(1, 2)
        pool.reserve("a", 1)
        for index in (-1, 2, True):
            with self.subTest(index=index), self.assertRaises(IndexError):
                pool.read("a", index)
        with self.assertRaises(ValueError):
            pool.reserve("a", 0)
