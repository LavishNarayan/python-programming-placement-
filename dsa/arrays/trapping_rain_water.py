"""LeetCode 42: Trapping Rain Water (Hard) — Arrays / Two Pointers.

Problem Summary:
    Given `n` non-negative integers representing an elevation map where the width
    of each bar is `1`, compute how much water it can trap after raining.

    At any index `i`, the water level above bar `i` is bounded by the tallest bar
    on its left (`max(height[0..i])`) and the tallest bar on its right
    (`max(height[i..n-1])`):

        water_at_i = min(left_max, right_max) - height[i]

Examples:
    >>> trap_rain_water([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1])
    6
    >>> trap_rain_water([4, 2, 0, 3, 2, 5])
    9
"""

from __future__ import annotations

from collections.abc import Sequence


def _validate_heights(height: Sequence[int]) -> None:
    """Validate that `height` is a sequence of non-negative, non-boolean integers."""
    if isinstance(height, (str, bytes, bytearray)) or not isinstance(height, Sequence):
        raise TypeError("height must be a sequence of non-negative ints, not str/bytes")

    for idx, bar in enumerate(height):
        if isinstance(bar, bool) or not isinstance(bar, int):
            raise TypeError(
                f"height[{idx}] must be a non-bool int, got {type(bar).__name__}"
            )
        if bar < 0:
            raise ValueError(f"height[{idx}] must be non-negative, got {bar}")


def trap_rain_water_brute_force(height: Sequence[int]) -> int:
    """Compute trapped rain water by scanning left and right maxima for every index.

    Time Complexity: O(n^2), where n = len(height), due to scanning left and right
        slices around each bar.
    Space Complexity: O(1) auxiliary space.
    """
    _validate_heights(height)
    n = len(height)
    if n < 3:
        return 0

    trapped = 0
    for i in range(n):
        left_max = height[i]
        for left_idx in range(i):
            if height[left_idx] > left_max:
                left_max = height[left_idx]

        right_max = height[i]
        for right_idx in range(i + 1, n):
            if height[right_idx] > right_max:
                right_max = height[right_idx]

        trapped += min(left_max, right_max) - height[i]

    return trapped


def trap_rain_water(height: Sequence[int]) -> int:
    """Compute trapped rain water optimally using converging two pointers.

    Invariant:
        Maintain `left` and `right` pointers along with running outer maxima
        `left_max = max(height[0..left])` and `right_max = max(height[right..n-1])`.
        - When `left_max <= right_max`, the true global right maximum for `left`
          is at least `right_max >= left_max`, so `left_max` is the exact bottleneck
          for index `left`.
        - Symmetrically, when `right_max < left_max`, `right_max` is the exact
          bottleneck for index `right`.

    Time Complexity: O(n), where n = len(height) — one validation pass plus a single
        converging two-pointer traversal visiting each bar at most once.
    Space Complexity: O(1) — uses only constant auxiliary memory for indices and
        running boundary maxima.
    """
    _validate_heights(height)
    n = len(height)
    if n < 3:
        return 0

    # Time Complexity: O(n) | Space Complexity: O(1)
    left = 0
    right = n - 1
    left_max = height[left]
    right_max = height[right]
    trapped = 0

    while left < right:
        if left_max <= right_max:
            left += 1
            if height[left] >= left_max:
                left_max = height[left]
            else:
                trapped += left_max - height[left]
        else:
            right -= 1
            if height[right] >= right_max:
                right_max = height[right]
            else:
                trapped += right_max - height[right]

    return trapped
