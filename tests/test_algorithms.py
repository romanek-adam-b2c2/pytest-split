import itertools
from collections import namedtuple
from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    from typing import List, Set

    from _pytest.nodes import Item

from pytest_split.algorithms import (
    AlgorithmBase,
    Algorithms,
)

item = namedtuple("item", "nodeid")  # noqa: PYI024


class TestAlgorithms:
    @pytest.mark.parametrize("algo_name", Algorithms.names())
    def test__split_test(self, algo_name):
        durations = {"a": 1, "b": 1, "c": 1}
        items = [item(x) for x in durations]
        algo = Algorithms[algo_name].value
        first, second, third = algo(splits=3, items=items, durations=durations)

        # each split should have one test
        assert first.selected == [item("a")]
        assert first.deselected == [item("b"), item("c")]
        assert first.duration == 1

        assert second.selected == [item("b")]
        assert second.deselected == [item("a"), item("c")]
        assert second.duration == 1

        assert third.selected == [item("c")]
        assert third.deselected == [item("a"), item("b")]
        assert third.duration == 1

    @pytest.mark.parametrize("algo_name", Algorithms.names())
    def test__split_tests_handles_tests_in_durations_but_missing_from_items(
        self, algo_name
    ):
        durations = {"a": 1, "b": 1}
        items = [item(x) for x in ["a"]]
        algo = Algorithms[algo_name].value
        splits = algo(splits=2, items=items, durations=durations)

        first, second = splits
        assert first.selected == [item("a")]
        assert second.selected == []

    @pytest.mark.parametrize("algo_name", Algorithms.names())
    def test__split_tests_handles_tests_with_missing_durations(self, algo_name):
        durations = {"a": 1}
        items = [item(x) for x in ["a", "b"]]
        algo = Algorithms[algo_name].value
        splits = algo(splits=2, items=items, durations=durations)

        first, second = splits
        assert first.selected == [item("a")]
        assert second.selected == [item("b")]

    def test__split_test_handles_large_duration_at_end(self):
        """NOTE: only least_duration does this correctly"""
        durations = {"a": 1, "b": 1, "c": 1, "d": 3}
        items = [item(x) for x in ["a", "b", "c", "d"]]
        algo = Algorithms["least_duration"].value
        splits = algo(splits=2, items=items, durations=durations)

        first, second = splits
        assert first.selected == [item("d")]
        assert second.selected == [item(x) for x in ["a", "b", "c"]]

    @pytest.mark.parametrize(
        ("algo_name", "expected"),
        [
            ("duration_based_chunks", [[item("a"), item("b")], [item("c"), item("d")]]),
            ("least_duration", [[item("a"), item("c")], [item("b"), item("d")]]),
        ],
    )
    def test__split_tests_calculates_avg_test_duration_only_on_present_tests(
        self, algo_name, expected
    ):
        # If the algo includes test e's duration to calculate the averge then
        # a will be expected to take a long time, and so 'a' will become its
        # own group. Intended behaviour is that a gets estimated duration 1 and
        # this will create more balanced groups.
        durations = {"b": 1, "c": 1, "d": 1, "e": 10000}
        items = [item(x) for x in ["a", "b", "c", "d"]]
        algo = Algorithms[algo_name].value
        splits = algo(splits=2, items=items, durations=durations)

        first, second = splits
        expected_first, expected_second = expected
        assert first.selected == expected_first
        assert second.selected == expected_second

    @pytest.mark.parametrize(
        ("algo_name", "expected"),
        [
            (
                "duration_based_chunks",
                [[item("a"), item("b"), item("c"), item("d")], [item("e")]],
            ),
            (
                "least_duration",
                [[item("e")], [item("a"), item("b"), item("c"), item("d")]],
            ),
        ],
    )
    def test__split_tests_maintains_relative_order_of_tests(self, algo_name, expected):
        durations = {"a": 2, "b": 3, "c": 4, "d": 5, "e": 10000}
        items = [item(x) for x in ["a", "b", "c", "d", "e"]]
        algo = Algorithms[algo_name].value
        splits = algo(splits=2, items=items, durations=durations)

        first, second = splits
        expected_first, expected_second = expected
        assert first.selected == expected_first
        assert second.selected == expected_second

    def test__split_tests_same_set_regardless_of_order(self):
        """NOTE: only least_duration does this correctly"""
        tests = ["a", "b", "c", "d", "e", "f", "g"]
        durations = {t: 1 for t in tests}
        items = [item(t) for t in tests]
        algo = Algorithms["least_duration"].value
        for n in (2, 3, 4):
            selected_each: List[Set[Item]] = [set() for _ in range(n)]
            for order in itertools.permutations(items):
                splits = algo(splits=n, items=order, durations=durations)
                for i, group in enumerate(splits):
                    if not selected_each[i]:
                        selected_each[i] = set(group.selected)
                    assert selected_each[i] == set(group.selected)

    def test__algorithms_members_derived_correctly(self):
        for a in Algorithms.names():
            assert issubclass(Algorithms[a].value.__class__, AlgorithmBase)

    def test__duration_based_chunks_handles_lengthy_outlier_optimally(self):
        """
        Test scenario with a lengthy outlier test that demonstrates the recursive binary search optimization.
        This shows the algorithm properly utilizes all groups while maintaining optimal max duration.

        Scenario: 10 fast tests (1s each) + 1 very slow test (100s)
        With 3 groups, optimal should isolate slow test and distribute fast tests optimally.
        """
        # 10 fast tests + 1 very slow outlier test
        durations = {f"test_{i}": 1 for i in range(1, 11)}
        durations["test_slow_outlier"] = 100

        items = [item(f"test_{i}") for i in range(1, 11)] + [item("test_slow_outlier")]

        algo = Algorithms["duration_based_chunks"].value
        groups = algo(splits=3, items=items, durations=durations)

        # Extract group durations for analysis
        group_durations = [group.duration for group in groups]

        # Verify the algorithm uses all available groups (no empty groups)
        non_empty_groups = [d for d in group_durations if d > 0]
        assert len(non_empty_groups) == 3, f"Should use all 3 groups, got {len(non_empty_groups)} non-empty groups"

        # The maximum duration should be optimal (100s - the slow test isolated)
        max_duration = max(group_durations)
        assert max_duration == 100.0, f"Max group duration should be 100s (slow test), got {max_duration}"

        # Verify the slow test is properly isolated in its own group
        slow_test_groups = [group for group in groups if item("test_slow_outlier") in group.selected]
        assert len(slow_test_groups) == 1, "Slow test should be in exactly one group"

        slow_group = slow_test_groups[0]
        assert slow_group.duration == 100.0, "Group with slow test should have duration 100s"

        # Verify fast tests are distributed across the remaining groups
        fast_test_groups = [group for group in groups if group != slow_group]
        total_fast_tests = sum(len(group.selected) for group in fast_test_groups)
        assert total_fast_tests == 10, f"Should have 10 fast tests distributed, got {total_fast_tests}"

        # Verify test order is preserved (tests appear in original sequence within groups)
        all_test_order = []
        for group in groups:
            all_test_order.extend([item.nodeid for item in group.selected])

        expected_order = [f"test_{i}" for i in range(1, 11)] + ["test_slow_outlier"]
        assert all_test_order == expected_order, f"Test order not preserved: {all_test_order}"

    def test__duration_based_chunks_performance_large_suite(self):
        """
        Test performance with larger test suite to verify optimizations work.
        This should complete in reasonable time (< 1 second) after optimizations.
        """
        import time

        # Create a larger test suite: 1000 tests with varying durations
        durations = {}
        for i in range(1000):
            # Mix of fast and slow tests to create optimization challenges
            if i % 100 == 0:
                durations[f"test_{i}"] = 10.0  # Slow outliers
            elif i % 10 == 0:
                durations[f"test_{i}"] = 2.0   # Medium tests
            else:
                durations[f"test_{i}"] = 1.0   # Fast tests

        items = [item(f"test_{i}") for i in range(1000)]

        algo = Algorithms["duration_based_chunks"].value

        # Time the algorithm execution
        start_time = time.time()
        groups = algo(splits=20, items=items, durations=durations)
        end_time = time.time()

        execution_time = end_time - start_time

        # Verify the algorithm completed in reasonable time (should be < 0.5s with optimizations)
        assert execution_time < 1.0, f"Algorithm took too long: {execution_time:.3f}s"

        # Verify correctness: all groups should be used and contain tests
        non_empty_groups = [g for g in groups if len(g.selected) > 0]
        assert len(non_empty_groups) == 20, f"Should use all 20 groups, got {len(non_empty_groups)}"

        # Verify total test count is preserved
        total_tests = sum(len(group.selected) for group in groups)
        assert total_tests == 1000, f"Should have 1000 tests total, got {total_tests}"

        # Verify reasonable load balancing (max duration shouldn't be too much larger than average)
        group_durations = [group.duration for group in groups]
        max_duration = max(group_durations)
        avg_duration = sum(durations.values()) / 20  # Expected average per group

        # With optimal partitioning, max should be close to theoretical optimum
        assert max_duration <= avg_duration * 2, f"Max duration {max_duration:.1f} should be <= {avg_duration * 2:.1f}"


class MyAlgorithm(AlgorithmBase):
    def __call__(self, a, b, c):
        """no-op"""


class MyOtherAlgorithm(AlgorithmBase):
    def __call__(self, a, b, c):
        """no-op"""


class TestAbstractAlgorithm:
    def test__hash__returns_correct_result(self):
        algo = MyAlgorithm()
        assert algo.__hash__() == hash(algo.__class__.__name__)

    def test__hash__returns_same_hash_for_same_class_instances(self):
        algo1 = MyAlgorithm()
        algo2 = MyAlgorithm()
        assert algo1.__hash__() == algo2.__hash__()

    def test__hash__returns_different_hash_for_different_classes(self):
        algo1 = MyAlgorithm()
        algo2 = MyOtherAlgorithm()
        assert algo1.__hash__() != algo2.__hash__()

    def test__eq__returns_true_for_same_instance(self):
        algo = MyAlgorithm()
        assert algo.__eq__(algo) is True

    def test__eq__returns_false_for_different_instance(self):
        algo1 = MyAlgorithm()
        algo2 = MyOtherAlgorithm()
        assert algo1.__eq__(algo2) is False

    def test__eq__returns_true_for_same_algorithm_different_instance(self):
        algo1 = MyAlgorithm()
        algo2 = MyAlgorithm()
        assert algo1.__eq__(algo2) is True

    def test__eq__returns_false_for_non_algorithm_object(self):
        algo = MyAlgorithm()
        other = "not an algorithm"
        assert algo.__eq__(other) is NotImplemented
