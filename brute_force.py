"""Solve a small Euclidean Travelling Salesman Problem by brute force.

This program generates every possible tour that starts and ends at
vertex 0, computes each tour's total Euclidean length, and returns the
shortest one.

Time complexity: O(n!)
"""

import math
from itertools import permutations
from typing import Sequence

import matplotlib.pyplot as plt


PointCoordinates = Sequence[float]
Tour = list[int]


def euclidean_distance(
    x_coords: PointCoordinates,
    y_coords: PointCoordinates,
    i: int,
    j: int,
) -> float:
    """Return the Euclidean distance between vertices i and j."""
    return math.hypot(
        x_coords[i] - x_coords[j],
        y_coords[i] - y_coords[j],
    )


def tour_length(
    tour: Sequence[int],
    x_coords: PointCoordinates,
    y_coords: PointCoordinates,
) -> float:
    """Return the total length of a closed tour."""
    return sum(
        euclidean_distance(x_coords, y_coords, tour[i], tour[i + 1])
        for i in range(len(tour) - 1)
    )


def solve_tsp_brute_force(
    x_coords: PointCoordinates,
    y_coords: PointCoordinates,
) -> tuple[Tour, float]:
    """Return an optimal tour and its length.

    Vertex 0 is fixed as the starting and ending vertex. The function
    examines every permutation of the remaining vertices.
    """
    if len(x_coords) != len(y_coords):
        raise ValueError(
            "x_coords and y_coords must contain the same number of values."
        )

    number_of_vertices = len(x_coords)

    if number_of_vertices < 2:
        raise ValueError("At least two vertices are required.")

    best_tour: Tour | None = None
    best_distance = math.inf

    for ordering in permutations(range(1, number_of_vertices)):
        candidate_tour = [0, *ordering, 0]
        candidate_distance = tour_length(
            candidate_tour,
            x_coords,
            y_coords,
        )

        if candidate_distance < best_distance:
            best_tour = candidate_tour
            best_distance = candidate_distance

    if best_tour is None:
        raise RuntimeError("No tour was generated.")

    return best_tour, best_distance


def plot_tour(
    tour: Sequence[int],
    x_coords: PointCoordinates,
    y_coords: PointCoordinates,
) -> None:
    """Plot the vertices and the edges of a tour."""
    plt.figure()

    for i in range(len(tour) - 1):
        start = tour[i]
        end = tour[i + 1]

        plt.plot(
            [x_coords[start], x_coords[end]],
            [y_coords[start], y_coords[end]],
        )

    plt.scatter(x_coords, y_coords)

    for index, (x_value, y_value) in enumerate(zip(x_coords, y_coords)):
        plt.text(x_value, y_value, str(index))

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Optimal TSP Tour: Brute-Force Search")
    plt.gca().set_aspect("equal", adjustable="box")
    plt.show()


def main() -> None:
    """Run the example instance."""
    x_coords = [1, 3, 5, 2, 6, 5, 4, 4, 7]
    y_coords = [4, 3, 2, 1, 0, 3, 2, 9, 2]

    optimal_tour, optimal_distance = solve_tsp_brute_force(
        x_coords,
        y_coords,
    )

    print("Optimal tour:")
    print(optimal_tour)

    print("\nOptimal distance:")
    print(f"{optimal_distance:.6f}")

    print("\nNumber of permutations examined:")
    print(math.factorial(len(x_coords) - 1))

    plot_tour(optimal_tour, x_coords, y_coords)


if __name__ == "__main__":
    main()