import numpy as np

from .common import Benchmark


class SearchSorted(Benchmark):
    params = [
        [100, 10_000, 1_000_000, 100_000_000],  # array sizes
        [1, 10, 100_000],                       # number of query elements
        ['ordered', 'random'],                  # query order
        [False, True],                          # use sorter
        [42, 18122022],                         # seed
        ['int32', 'float32', 'float64'],        # dtype
    ]
    param_names = ['array_size', 'n_queries', 'query_order', 'use_sorter', 'seed',
                   'dtype']

    def setup(self, array_size, n_queries, query_order, use_sorter, seed, dtype):
        self.arr = np.arange(array_size, dtype=dtype)

        rng = np.random.default_rng(seed)

        low = -array_size // 10
        high = array_size + array_size // 10

        self.queries = rng.integers(low, high, size=n_queries,
                                    dtype=np.int32).astype(dtype, copy=False)
        if query_order == 'ordered':
            self.queries.sort()

        if use_sorter:
            rng.shuffle(self.arr)
            self.sorter = self.arr.argsort()
        else:
            self.sorter = None

    def time_searchsorted(self, array_size, n_queries, query_order, use_sorter, seed,
                          dtype):
        np.searchsorted(self.arr, self.queries, sorter=self.sorter)
