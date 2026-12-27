import numpy as np

from .common import Benchmark


def make_search_inputs(array_size, queries_shape, use_sorter, seed):
    arr = np.arange(array_size, dtype=np.int32)

    rng = np.random.default_rng(seed)

    low = -array_size // 10
    high = array_size + array_size // 10

    queries = rng.integers(low, high, size=queries_shape, dtype=np.int32)

    if use_sorter:
        rng.shuffle(arr)
        sorter = arr.argsort()
    else:
        sorter = None

    return arr, queries, sorter


class SearchSorted(Benchmark):
    params = [
        [100, 10_000, 1_000_000, 100_000_000],  # array sizes
        [100_000],                              # number of query elements
        ['ordered', 'random'],                  # query order
        [False, True],                          # use sorter
        [42, 18122022],                         # seed
    ]
    param_names = ['array_size', 'n_queries', 'query_order', 'use_sorter', 'seed']

    def setup(self, array_size, n_queries, query_order, use_sorter, seed):
        self.arr, self.queries, self.sorter = make_search_inputs(
            array_size, n_queries, use_sorter, seed)
        if query_order == 'ordered':
            self.queries.sort()

    def time_searchsorted(self, array_size, n_queries, query_order, use_sorter, seed):
        np.searchsorted(self.arr, self.queries, sorter=self.sorter)


class SearchSortedFewQueries(Benchmark):
    # Each call searches a different set of queries, so repeated calls do not
    # benefit from searching the same values again.
    n_query_sets = 65_536
    params = [
        [100, 10_000, 1_000_000, 100_000_000],  # array sizes
        [1, 10],                                # number of query elements
        [False, True],                          # use sorter
        [42, 18122022],                         # seed
    ]
    param_names = ['array_size', 'n_queries', 'use_sorter', 'seed']

    def setup(self, array_size, n_queries, use_sorter, seed):
        self.arr, self.queries, self.sorter = make_search_inputs(
            array_size, (self.n_query_sets, n_queries), use_sorter, seed)
        self.index = 0

    def time_searchsorted(self, array_size, n_queries, use_sorter, seed):
        self.index = (self.index + 1) % self.n_query_sets
        np.searchsorted(self.arr, self.queries[self.index], sorter=self.sorter)
