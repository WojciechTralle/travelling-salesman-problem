"""Solve a Euclidean Travelling Salesman Problem with dynamic programming.

This implementation uses recursive dynamic programming with memoization.
A state is determined by the current vertex and the set of vertices that
still need to be visited.

The algorithm returns an optimal tour.

Time complexity: O(n^2 * 2^n)
Space complexity: O(n * 2^n)
"""

import math
from functools import lru_cache
from typing import Sequence

import matplotlib.pyplot as plt


Coordinates = Sequence[float]
Tour = list[int]


def validate_coordinates(
    x_coords: Coordinates,
    y_coords: Coordinates,
) -> None:
    """Validate the coordinate lists."""
    if len(x_coords) != len(y_coords):
        raise ValueError(
            "x_coords and y_coords must contain the same number of values."
        )

    if len(x_coords) < 2:
        raise ValueError("At least two vertices are required.")


def build_distance_matrix(
    x_coords: Coordinates,
    y_coords: Coordinates,
) -> list[list[float]]:
    """Return the Euclidean distance matrix for the given vertices."""
    validate_coordinates(x_coords, y_coords)

    number_of_vertices = len(x_coords)

    return [
        [
            math.hypot(
                x_coords[i] - x_coords[j],
                y_coords[i] - y_coords[j],
            )
            for j in range(number_of_vertices)
        ]
        for i in range(number_of_vertices)
    ]


def solve_tsp_held_karp(
    x_coords: Coordinates,
    y_coords: Coordinates,
) -> tuple[Tour, float]:
    """Return an optimal TSP tour and its total length.

    Vertex 0 is fixed as the starting and ending vertex.
    """
    distance_matrix = build_distance_matrix(x_coords, y_coords)
    number_of_vertices = len(x_coords)

    @lru_cache(maxsize=None)
    def solve_subproblem(
        current_vertex: int,
        remaining_vertices: tuple[int, ...],
    ) -> tuple[float, tuple[int, ...]]:
        """Return the optimal remaining distance and path.

        The returned path begins at current_vertex and visits every
        vertex in remaining_vertices before returning to vertex 0.
        """
        if not remaining_vertices:
            return distance_matrix[current_vertex][0], (current_vertex,)

        best_distance = math.inf
        best_path: tuple[int, ...] | None = None

        for next_vertex in remaining_vertices:
            next_remaining = tuple(
                vertex
                for vertex in remaining_vertices
                if vertex != next_vertex
            )

            remaining_distance, remaining_path = solve_subproblem(
                next_vertex,
                next_remaining,
            )

            candidate_distance = (
                distance_matrix[current_vertex][next_vertex]
                + remaining_distance
            )

            if candidate_distance < best_distance:
                best_distance = candidate_distance
                best_path = (current_vertex,) + remaining_path

        if best_path is None:
            raise RuntimeError("No valid path was found.")

        return best_distance, best_path

    optimal_distance, partial_tour = solve_subproblem(
        0,
        tuple(range(1, number_of_vertices)),
    )

    optimal_tour = [*partial_tour, 0]

    return optimal_tour, optimal_distance


def plot_tour(
    tour: Sequence[int],
    x_coords: Coordinates,
    y_coords: Coordinates,
) -> None:
    """Plot the vertices and edges of a tour."""
    validate_coordinates(x_coords, y_coords)

    plt.figure()

    for start, end in zip(tour, tour[1:]):
        plt.plot(
            [x_coords[start], x_coords[end]],
            [y_coords[start], y_coords[end]],
        )

    plt.scatter(x_coords, y_coords)

    for index, (x_value, y_value) in enumerate(zip(x_coords, y_coords)):
        plt.text(x_value, y_value, str(index))

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Optimal TSP Tour: Held--Karp Dynamic Programming")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.show()


def main() -> None:
    """Run the example instance."""
    x_coords = [1, 3, 5, 2, 6, 5, 4, 4, 7]
    y_coords = [4, 3, 2, 1, 0, 3, 2, 9, 2]

    optimal_tour, optimal_distance = solve_tsp_held_karp(
        x_coords,
        y_coords,
    )

    print("Optimal tour:")
    print(optimal_tour)

    print("\nOptimal distance:")
    print(f"{optimal_distance:.6f}")

    plot_tour(
        optimal_tour,
        x_coords,
        y_coords,
    )


if __name__ == "__main__":
    main()