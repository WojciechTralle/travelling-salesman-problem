"""Approximate a Euclidean Travelling Salesman Problem using an MST.

This implementation computes a minimum spanning tree with Prim's
algorithm, performs a preorder traversal of the tree, and uses the
resulting vertex order to construct a Hamiltonian cycle.

For metric TSP instances, the resulting tour has length at most twice
the length of an optimal tour.

Time complexity: O(n^2)
Space complexity: O(n^2)
"""

from dataclasses import dataclass
import math
import random
from typing import Sequence

import matplotlib.pyplot as plt


@dataclass(frozen=True)
class Point:
    """Represent a point in the Euclidean plane."""

    x: float
    y: float


DistanceMatrix = Sequence[Sequence[float]]
Tour = list[int]


def euclidean_distance(point_1: Point, point_2: Point) -> float:
    """Return the Euclidean distance between two points."""
    return math.hypot(
        point_1.x - point_2.x,
        point_1.y - point_2.y,
    )


def build_distance_matrix(points: Sequence[Point]) -> list[list[float]]:
    """Return the complete Euclidean distance matrix for the points."""
    if len(points) < 2:
        raise ValueError("At least two points are required.")

    return [
        [
            euclidean_distance(points[i], points[j])
            for j in range(len(points))
        ]
        for i in range(len(points))
    ]


def find_min_unvisited_vertex(
    key_values: Sequence[float],
    in_tree: Sequence[bool],
) -> int:
    """Return the unvisited vertex with the smallest key value."""
    best_vertex: int | None = None
    best_value = math.inf

    for vertex, value in enumerate(key_values):
        if not in_tree[vertex] and value < best_value:
            best_vertex = vertex
            best_value = value

    if best_vertex is None:
        raise RuntimeError("No unvisited vertex could be selected.")

    return best_vertex


def prim_mst(distance_matrix: DistanceMatrix) -> list[int]:
    """Return the parent array of a minimum spanning tree.

    Vertex 0 is used as the root. For each vertex i other than the root,
    parents[i] gives the parent of i in the minimum spanning tree.
    """
    number_of_vertices = len(distance_matrix)

    if number_of_vertices < 2:
        raise ValueError("The graph must contain at least two vertices.")

    if any(len(row) != number_of_vertices for row in distance_matrix):
        raise ValueError("The distance matrix must be square.")

    key_values = [math.inf] * number_of_vertices
    parents = [-1] * number_of_vertices
    in_tree = [False] * number_of_vertices

    key_values[0] = 0.0

    for _ in range(number_of_vertices):
        current_vertex = find_min_unvisited_vertex(
            key_values,
            in_tree,
        )

        in_tree[current_vertex] = True

        for neighbor in range(number_of_vertices):
            edge_weight = distance_matrix[current_vertex][neighbor]

            if (
                not in_tree[neighbor]
                and current_vertex != neighbor
                and edge_weight < key_values[neighbor]
            ):
                key_values[neighbor] = edge_weight
                parents[neighbor] = current_vertex

    return parents


def build_children_lists(parents: Sequence[int]) -> list[list[int]]:
    """Convert a parent array into lists of children."""
    children = [[] for _ in parents]

    for vertex in range(1, len(parents)):
        parent = parents[vertex]

        if parent < 0:
            raise ValueError(
                f"Vertex {vertex} does not have a valid parent."
            )

        children[parent].append(vertex)

    return children


def preorder_traversal(
    parents: Sequence[int],
    root: int = 0,
) -> list[int]:
    """Return the preorder traversal of a rooted tree."""
    if not 0 <= root < len(parents):
        raise ValueError("The root index is outside the valid range.")

    children = build_children_lists(parents)
    traversal: list[int] = []

    def visit(vertex: int) -> None:
        traversal.append(vertex)

        for child in children[vertex]:
            visit(child)

    visit(root)

    return traversal


def tour_length(
    tour: Sequence[int],
    distance_matrix: DistanceMatrix,
) -> float:
    """Return the total length of a closed tour."""
    return sum(
        distance_matrix[start][end]
        for start, end in zip(tour, tour[1:])
    )


def solve_tsp_mst_approximation(
    points: Sequence[Point],
) -> tuple[Tour, float, list[int]]:
    """Return an MST-based approximate TSP tour.

    The returned tuple contains:

    - the closed Hamiltonian tour;
    - its total length;
    - the parent array of the minimum spanning tree.
    """
    distance_matrix = build_distance_matrix(points)
    parents = prim_mst(distance_matrix)

    preorder = preorder_traversal(parents, root=0)
    tour = [*preorder, preorder[0]]

    distance = tour_length(tour, distance_matrix)

    return tour, distance, parents


def plot_tour(
    points: Sequence[Point],
    tour: Sequence[int],
    title: str,
    show_labels: bool = True,
) -> None:
    """Plot the points and edges of a closed tour."""
    plt.figure()

    for start, end in zip(tour, tour[1:]):
        plt.plot(
            [points[start].x, points[end].x],
            [points[start].y, points[end].y],
        )

    plt.scatter(
        [point.x for point in points],
        [point.y for point in points],
    )

    if show_labels:
        for index, point in enumerate(points):
            plt.text(point.x, point.y, str(index))

    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(title)
    plt.gca().set_aspect("equal", adjustable="box")
    plt.show()


def generate_random_points(
    number_of_points: int,
    seed: int | None = None,
) -> list[Point]:
    """Return randomly generated points in the unit square."""
    if number_of_points < 2:
        raise ValueError("At least two points are required.")

    random_generator = random.Random(seed)

    return [
        Point(
            random_generator.random(),
            random_generator.random(),
        )
        for _ in range(number_of_points)
    ]


def main() -> None:
    """Run the fixed and random example instances."""
    x_coords = [1, 3, 5, 2, 6, 5, 4, 4, 7]
    y_coords = [4, 3, 2, 1, 0, 3, 2, 9, 2]

    points = [
        Point(x, y)
        for x, y in zip(x_coords, y_coords)
    ]

    tour, distance, parents = solve_tsp_mst_approximation(points)

    print("MST parent array:")
    print(parents)

    print("\nApproximate Hamiltonian tour:")
    print(tour)

    print("\nTour length:")
    print(f"{distance:.6f}")

    plot_tour(
        points,
        tour,
        title="TSP Tour: MST 2-Approximation",
    )

    random_points = generate_random_points(
        number_of_points=150,
        seed=42,
    )

    random_tour, random_distance, _ = solve_tsp_mst_approximation(
        random_points
    )

    print("\nRandom 150-city instance tour length:")
    print(f"{random_distance:.6f}")

    plot_tour(
        random_points,
        random_tour,
        title="MST 2-Approximation: 150 Random Cities",
        show_labels=False,
    )


if __name__ == "__main__":
    main()