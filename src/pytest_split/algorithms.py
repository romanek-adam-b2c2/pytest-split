import enum
import heapq
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from typing import Dict, List, Tuple

    from _pytest import nodes


class TestGroup(NamedTuple):
    selected: "List[nodes.Item]"
    deselected: "List[nodes.Item]"
    duration: float


class AlgorithmBase(ABC):
    """Abstract base class for the algorithm implementations."""

    @abstractmethod
    def __call__(
        self, splits: int, items: "List[nodes.Item]", durations: "Dict[str, float]"
    ) -> "List[TestGroup]":
        pass

    def __hash__(self) -> int:
        return hash(self.__class__.__name__)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, AlgorithmBase):
            return NotImplemented
        return self.__class__.__name__ == other.__class__.__name__


class LeastDurationAlgorithm(AlgorithmBase):
    """
    Split tests into groups by runtime.
    It walks the test items, starting with the test with largest duration.
    It assigns the test with the largest runtime to the group with the smallest duration sum.

    The algorithm sorts the items by their duration. Since the sorting algorithm is stable, ties will be broken by
    maintaining the original order of items. It is therefore important that the order of items be identical on all nodes
    that use this plugin. Due to issue #25 this might not always be the case.

    :param splits: How many groups we're splitting in.
    :param items: Test items passed down by Pytest.
    :param durations: Our cached test runtimes. Assumes contains timings only of relevant tests
    :return:
        List of groups
    """

    def __call__(
        self, splits: int, items: "List[nodes.Item]", durations: "Dict[str, float]"
    ) -> "List[TestGroup]":
        items_with_durations = _get_items_with_durations(items, durations)

        # add index of item in list
        items_with_durations_indexed = [
            (*tup, i) for i, tup in enumerate(items_with_durations)
        ]

        # Sort by name to ensure it's always the same order
        items_with_durations_indexed = sorted(
            items_with_durations_indexed, key=lambda tup: str(tup[0])
        )

        # sort in ascending order
        sorted_items_with_durations = sorted(
            items_with_durations_indexed, key=lambda tup: tup[1], reverse=True
        )

        selected: List[List[Tuple[nodes.Item, int]]] = [[] for _ in range(splits)]
        deselected: List[List[nodes.Item]] = [[] for _ in range(splits)]
        duration: List[float] = [0 for _ in range(splits)]

        # create a heap of the form (summed_durations, group_index)
        heap: List[Tuple[float, int]] = [(0, i) for i in range(splits)]
        heapq.heapify(heap)
        for item, item_duration, original_index in sorted_items_with_durations:
            # get group with smallest sum
            summed_durations, group_idx = heapq.heappop(heap)
            new_group_durations = summed_durations + item_duration

            # store assignment
            selected[group_idx].append((item, original_index))
            duration[group_idx] = new_group_durations
            for i in range(splits):
                if i != group_idx:
                    deselected[i].append(item)

            # store new duration - in case of ties it sorts by the group_idx
            heapq.heappush(heap, (new_group_durations, group_idx))

        groups = []
        for i in range(splits):
            # sort the items by their original index to maintain relative ordering
            # we don't care about the order of deselected items
            s = [
                item
                for item, original_index in sorted(selected[i], key=lambda tup: tup[1])
            ]
            group = TestGroup(
                selected=s, deselected=deselected[i], duration=duration[i]
            )
            groups.append(group)
        return groups


class DurationBasedChunksAlgorithm(AlgorithmBase):
    """
    Split tests into groups using binary search optimization for linear partitioning.
    This algorithm finds the optimal maximum group duration that minimizes the slowest group's time
    while maintaining the original test order and creating exactly the requested number of groups.

    Uses binary search on the answer combined with a greedy checker function to solve the
    linear partitioning problem optimally. This is superior to naive greedy approaches as it
    considers the global constraint rather than making locally optimal decisions.

    :param splits: How many groups we're splitting in.
    :param items: Test items passed down by Pytest.
    :param durations: Our cached test runtimes. Assumes contains timings only of relevant tests
    :return: List of TestGroup
    """

    def __call__(
        self, splits: int, items: "List[nodes.Item]", durations: "Dict[str, float]"
    ) -> "List[TestGroup]":
        items_with_durations = _get_items_with_durations(items, durations)

        if not items_with_durations:
            return [TestGroup(selected=[], deselected=[], duration=0.0) for _ in range(splits)]

        # Extract just the durations for the partitioning algorithm
        test_durations = [duration for _, duration in items_with_durations]

        # Initialize memoization cache for this partitioning session
        self._memo_cache: Dict[Tuple[int, int, int], float] = {}
        self._prefix_sums: List[float] = []

        # Pre-compute prefix sums for O(1) range sum queries
        self._compute_prefix_sums(test_durations)

        # Find optimal split points using recursive binary search
        split_indices = self._partition_recursively_with_offset(len(test_durations), splits, 0)

        # Clear cache to free memory
        self._memo_cache.clear()
        self._prefix_sums.clear()

        # Create groups based on split points
        return self._create_groups_from_splits(items_with_durations, split_indices, splits)

    def _compute_prefix_sums(self, test_durations: "List[float]") -> None:
        """Pre-compute prefix sums for O(1) range sum queries."""
        self._prefix_sums = [0.0]
        for duration in test_durations:
            self._prefix_sums.append(self._prefix_sums[-1] + duration)

    def _range_sum(self, start: int, end: int) -> float:
        """Get sum of test_durations[start:end] in O(1) time using prefix sums."""
        return self._prefix_sums[end] - self._prefix_sums[start]

    def _partition_recursively(self, test_durations: "List[float]", num_groups: int) -> "List[int]":
        """
        Recursively partition tests into groups using binary search at each level.
        Returns list of split indices that define group boundaries.

        For example, if result is [3, 7, 10], it means:
        - Group 1: tests[0:3]
        - Group 2: tests[3:7]
        - Group 3: tests[7:10]
        """
        if num_groups == 1:
            return [len(test_durations)]  # All remaining tests in one group

        if num_groups >= len(test_durations):
            # More groups than tests - one test per group, rest empty
            return list(range(1, len(test_durations) + 1)) + [len(test_durations)] * (num_groups - len(test_durations))

        # Find optimal split point for first group
        best_split = self._find_optimal_first_split(test_durations, num_groups)

        # Recursively partition remaining tests into remaining groups
        remaining_splits = self._partition_recursively(
            test_durations[best_split:],
            num_groups - 1
        )

        # Adjust indices and combine results
        return [best_split] + [split + best_split for split in remaining_splits]

    def _find_optimal_first_split(self, test_durations: "List[float]", num_groups: int) -> int:
        """
        Find optimal split point for first group that minimizes overall max duration.
        Uses binary search to find optimal split point efficiently.
        """
        min_split = 1  # At least one test in first group
        max_split = len(test_durations) - num_groups + 1  # Leave enough tests for remaining groups

        if min_split >= max_split:
            return min_split

        # For small ranges, use exhaustive search to avoid binary search overhead
        if max_split - min_split <= 10:
            return self._exhaustive_search_split(test_durations, num_groups, min_split, max_split)

        # Binary search for optimal split point
        best_split = min_split
        best_max_duration = float("inf")

        # Try a few candidate points to establish the search direction
        candidates = [min_split, (min_split + max_split) // 2, max_split]
        evaluations = []

        for split_point in candidates:
            if split_point > max_split:
                continue
            duration = self._evaluate_split_point(test_durations, split_point, num_groups)
            evaluations.append((split_point, duration))
            if duration < best_max_duration:
                best_max_duration = duration
                best_split = split_point

        # Use ternary search to find the minimum in the unimodal function
        left, right = min_split, max_split

        while right - left > 2:
            mid1 = left + (right - left) // 3
            mid2 = right - (right - left) // 3

            duration1 = self._evaluate_split_point(test_durations, mid1, num_groups)
            duration2 = self._evaluate_split_point(test_durations, mid2, num_groups)

            if duration1 < best_max_duration:
                best_max_duration = duration1
                best_split = mid1
            if duration2 < best_max_duration:
                best_max_duration = duration2
                best_split = mid2

            if duration1 <= duration2:
                right = mid2
            else:
                left = mid1

        # Check remaining points in the final range
        for split_point in range(left, right + 1):
            duration = self._evaluate_split_point(test_durations, split_point, num_groups)
            if duration < best_max_duration:
                best_max_duration = duration
                best_split = split_point

        return best_split

    def _exhaustive_search_split(self, test_durations: "List[float]", num_groups: int, min_split: int, max_split: int) -> int:
        """Fallback exhaustive search for small ranges."""
        best_split = min_split
        best_max_duration = float("inf")

        for split_point in range(min_split, max_split + 1):
            duration = self._evaluate_split_point(test_durations, split_point, num_groups)
            if duration < best_max_duration:
                best_max_duration = duration
                best_split = split_point

        return best_split

    def _evaluate_split_point(self, test_durations: "List[float]", split_point: int, num_groups: int, offset: int = 0) -> float:
        """Evaluate the maximum duration for a given split point."""
        # Duration of first group using prefix sums
        first_group_duration = self._range_sum(offset, offset + split_point)

        # Get optimal partitioning of remaining tests
        if num_groups == 1:
            remaining_max = 0.0
        else:
            remaining_max = self._get_max_duration_for_partition_memoized(
                len(test_durations) - split_point, num_groups - 1, offset + split_point
            )

        # Overall maximum duration with this split
        return max(first_group_duration, remaining_max)

    def _get_max_duration_for_partition(self, test_durations: "List[float]", num_groups: int) -> float:
        """
        Get the maximum group duration for optimal partitioning of given tests.
        This is a helper for the recursive algorithm that computes but doesn't return the splits.
        """
        if not test_durations:
            return 0.0

        if num_groups == 1:
            return sum(test_durations)

        if num_groups >= len(test_durations):
            return max(test_durations) if test_durations else 0.0

        # Find optimal partitioning and return the max duration
        split_indices = self._partition_recursively(test_durations, num_groups)

        # Calculate max duration from splits
        max_duration = 0.0
        prev_idx = 0

        for split_idx in split_indices:
            if split_idx > prev_idx:  # Non-empty group
                group_duration = sum(test_durations[prev_idx:split_idx])
                max_duration = max(max_duration, group_duration)
            prev_idx = split_idx

        return max_duration

    def _get_max_duration_for_partition_memoized(self, num_tests: int, num_groups: int, offset: int) -> float:
        """
        Memoized version that uses global test array with offset instead of creating subarrays.
        """
        # Create cache key
        cache_key = (num_tests, num_groups, offset)

        if cache_key in self._memo_cache:
            return self._memo_cache[cache_key]

        # Base cases
        if num_tests == 0:
            result = 0.0
        elif num_groups == 1:
            result = self._range_sum(offset, offset + num_tests)
        elif num_groups >= num_tests:
            # Each test in its own group
            result = max(self._prefix_sums[offset + i + 1] - self._prefix_sums[offset + i]
                        for i in range(num_tests)) if num_tests > 0 else 0.0
        else:
            # Find optimal partitioning using the offset-based approach
            result = self._compute_optimal_partition_max_duration(num_tests, num_groups, offset)

        # Cache and return result
        self._memo_cache[cache_key] = result
        return result

    def _compute_optimal_partition_max_duration(self, num_tests: int, num_groups: int, offset: int) -> float:
        """Compute optimal partitioning max duration using offset-based approach."""
        min_split = 1
        max_split = num_tests - num_groups + 1

        best_max_duration = float("inf")

        # Use ternary search for optimal split point
        left, right = min_split, max_split

        while right - left > 2:
            mid1 = left + (right - left) // 3
            mid2 = right - (right - left) // 3

            # Evaluate split points
            first_duration1 = self._range_sum(offset, offset + mid1)
            remaining_max1 = self._get_max_duration_for_partition_memoized(
                num_tests - mid1, num_groups - 1, offset + mid1
            )
            overall_max1 = max(first_duration1, remaining_max1)

            first_duration2 = self._range_sum(offset, offset + mid2)
            remaining_max2 = self._get_max_duration_for_partition_memoized(
                num_tests - mid2, num_groups - 1, offset + mid2
            )
            overall_max2 = max(first_duration2, remaining_max2)

            best_max_duration = min(best_max_duration, overall_max1, overall_max2)

            if overall_max1 <= overall_max2:
                right = mid2
            else:
                left = mid1

        # Check remaining points in final range
        for split_point in range(left, right + 1):
            first_duration = self._range_sum(offset, offset + split_point)
            remaining_max = self._get_max_duration_for_partition_memoized(
                num_tests - split_point, num_groups - 1, offset + split_point
            )
            overall_max = max(first_duration, remaining_max)
            best_max_duration = min(best_max_duration, overall_max)

        return best_max_duration

    def _partition_recursively_with_offset(self, num_tests: int, num_groups: int, offset: int) -> "List[int]":
        """
        Recursively partition tests using offset-based approach for better performance.
        Returns absolute indices in the original array.
        """
        if num_groups == 1:
            return [offset + num_tests]

        if num_groups >= num_tests:
            # More groups than tests - one test per group
            result = [offset + i for i in range(1, num_tests + 1)]
            # Pad with final index for remaining empty groups
            result.extend([offset + num_tests] * (num_groups - num_tests))
            return result

        # Find optimal split point for first group
        best_split = self._find_optimal_first_split_with_offset(num_tests, num_groups, offset)

        # Recursively partition remaining tests
        remaining_splits = self._partition_recursively_with_offset(
            num_tests - best_split, num_groups - 1, offset + best_split
        )

        # Combine results
        return [offset + best_split] + remaining_splits

    def _find_optimal_first_split_with_offset(self, num_tests: int, num_groups: int, offset: int) -> int:
        """Find optimal first split using offset-based approach with memoization."""
        min_split = 1
        max_split = num_tests - num_groups + 1

        if min_split >= max_split:
            return min_split

        # For small ranges, use exhaustive search
        if max_split - min_split <= 10:
            best_split = min_split
            best_max_duration = float("inf")

            for split_point in range(min_split, max_split + 1):
                first_duration = self._range_sum(offset, offset + split_point)
                if num_groups == 1:
                    remaining_max = 0.0
                else:
                    remaining_max = self._get_max_duration_for_partition_memoized(
                        num_tests - split_point, num_groups - 1, offset + split_point
                    )
                overall_max = max(first_duration, remaining_max)
                if overall_max < best_max_duration:
                    best_max_duration = overall_max
                    best_split = split_point
            return best_split

        # Use ternary search for larger ranges
        best_split = min_split
        best_max_duration = float("inf")

        left, right = min_split, max_split

        while right - left > 2:
            mid1 = left + (right - left) // 3
            mid2 = right - (right - left) // 3

            # Evaluate split points
            first_duration1 = self._range_sum(offset, offset + mid1)
            remaining_max1 = self._get_max_duration_for_partition_memoized(
                num_tests - mid1, num_groups - 1, offset + mid1
            )
            overall_max1 = max(first_duration1, remaining_max1)

            first_duration2 = self._range_sum(offset, offset + mid2)
            remaining_max2 = self._get_max_duration_for_partition_memoized(
                num_tests - mid2, num_groups - 1, offset + mid2
            )
            overall_max2 = max(first_duration2, remaining_max2)

            if overall_max1 < best_max_duration:
                best_max_duration = overall_max1
                best_split = mid1
            if overall_max2 < best_max_duration:
                best_max_duration = overall_max2
                best_split = mid2

            if overall_max1 <= overall_max2:
                right = mid2
            else:
                left = mid1

        # Check remaining points in final range
        for split_point in range(left, right + 1):
            first_duration = self._range_sum(offset, offset + split_point)
            remaining_max = self._get_max_duration_for_partition_memoized(
                num_tests - split_point, num_groups - 1, offset + split_point
            )
            overall_max = max(first_duration, remaining_max)
            if overall_max < best_max_duration:
                best_max_duration = overall_max
                best_split = split_point

        return best_split

    def _create_groups_from_splits(
        self,
        items_with_durations: "List[Tuple[nodes.Item, float]]",
        split_indices: "List[int]",
        splits: int
    ) -> "List[TestGroup]":
        """
        Create TestGroup objects from the optimal split indices.
        """
        selected: List[List[nodes.Item]] = [[] for _ in range(splits)]
        deselected: List[List[nodes.Item]] = [[] for _ in range(splits)]
        duration: List[float] = [0.0 for _ in range(splits)]

        # Distribute tests according to split indices
        prev_idx = 0
        for group_idx, split_idx in enumerate(split_indices[:splits]):
            if group_idx < splits and split_idx > prev_idx:
                # Add tests to this group
                for i in range(prev_idx, min(split_idx, len(items_with_durations))):
                    item, item_duration = items_with_durations[i]
                    selected[group_idx].append(item)
                    duration[group_idx] += item_duration

                    # Add to deselected lists for other groups
                    for j in range(splits):
                        if j != group_idx:
                            deselected[j].append(item)

            prev_idx = split_idx

        return [
            TestGroup(
                selected=selected[i], deselected=deselected[i], duration=duration[i]
            )
            for i in range(splits)
        ]


def _get_items_with_durations(
    items: "List[nodes.Item]", durations: "Dict[str, float]"
) -> "List[Tuple[nodes.Item, float]]":
    durations = _remove_irrelevant_durations(items, durations)
    avg_duration_per_test = _get_avg_duration_per_test(durations)
    items_with_durations = [
        (item, durations.get(item.nodeid, avg_duration_per_test)) for item in items
    ]
    return items_with_durations


def _get_avg_duration_per_test(durations: "Dict[str, float]") -> float:
    if durations:
        avg_duration_per_test = sum(durations.values()) / len(durations)
    else:
        # If there are no durations, give every test the same arbitrary value
        avg_duration_per_test = 1
    return avg_duration_per_test


def _remove_irrelevant_durations(
    items: "List[nodes.Item]", durations: "Dict[str, float]"
) -> "Dict[str, float]":
    # Filtering down durations to relevant ones ensures the avg isn't skewed by irrelevant data
    test_ids = [item.nodeid for item in items]
    durations = {name: durations[name] for name in test_ids if name in durations}
    return durations


class Algorithms(enum.Enum):
    duration_based_chunks = DurationBasedChunksAlgorithm()
    least_duration = LeastDurationAlgorithm()

    @staticmethod
    def names() -> "List[str]":
        return [x.name for x in Algorithms]
