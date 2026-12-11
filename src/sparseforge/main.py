import os
import time
from urllib.request import urlretrieve

import matplotlib.pyplot as plt
import numpy as np
import scipy.sparse as sp

# Package-local imports
from . import benchmark_operations
from . import mesh_utils


def assemble_dense_matrix(elements, n_nodes, n_repeats=1):
    """Assemble a dense matrix using NumPy indexing."""

    element_matrix = np.ones((3, 3))

    # Repeat the calculation to obtain a more reliable timing
    times = []
    matrix = None

    for _ in range(n_repeats):
        matrix = np.zeros((n_nodes, n_nodes))

        start_time = time.time()

        for element in elements:
            matrix[np.ix_(element, element)] += element_matrix

        times.append(time.time() - start_time)

    assembly_time = np.min(times)

    return matrix, assembly_time


def assemble_sparse_matrix(elements, n_nodes, n_repeats=1):
    """Assemble a sparse matrix using the COO format."""

    element_matrix = np.ones((3, 3))

    # Repeat the calculation to obtain a more reliable timing
    times = []
    sparse_matrix = None

    for _ in range(n_repeats):
        start_time = time.time()

        # Each triangular element contributes a 3 x 3 matrix,
        # which contains nine entries.
        number_of_elements = len(elements)
        number_of_entries = number_of_elements * 9

        # Pre-allocate the COO arrays
        row_indices = np.zeros(number_of_entries, dtype=np.int32)
        column_indices = np.zeros(number_of_entries, dtype=np.int32)
        data = np.zeros(number_of_entries)

        # Fill the COO arrays
        for element_index, element in enumerate(elements):
            base_index = element_index * 9

            for i in range(3):
                for j in range(3):
                    index = base_index + i * 3 + j

                    row_indices[index] = element[i]
                    column_indices[index] = element[j]
                    data[index] = element_matrix[i, j]

        # Construct the matrix in COO format
        coo_matrix = sp.coo_matrix(
            (data, (row_indices, column_indices)),
            shape=(n_nodes, n_nodes),
        )

        # Convert to CSR for efficient calculations.
        # Duplicate entries are summed during the conversion.
        sparse_matrix = coo_matrix.tocsr()

        times.append(time.time() - start_time)

    assembly_time = np.min(times)

    return sparse_matrix, assembly_time


def run_performance_comparison(mesh_files):
    """Run the dense-versus-sparse performance comparison."""

    results = []

    print("=== Dense vs Sparse Matrix Performance Comparison ===\n")

    for mesh_file in mesh_files:
        try:
            print(f"Processing {mesh_file}...")

            nodes, elements = mesh_utils.read_gmsh(mesh_file)
            n_nodes = np.max(elements) + 1

            # Use more repetitions for small, fast calculations
            if n_nodes < 1000:
                assembly_repeats = 20
                matvec_repeats = 50
            elif n_nodes < 10000:
                assembly_repeats = 10
                matvec_repeats = 20
            else:
                assembly_repeats = 5
                matvec_repeats = 10

            # Dense matrix assembly
            print(
                f"  Assembling dense matrix "
                f"({assembly_repeats} runs)..."
            )

            dense_matrix, dense_assembly_time = (
                assemble_dense_matrix(
                    elements,
                    n_nodes,
                    assembly_repeats,
                )
            )

            # Sparse matrix assembly
            print(
                f"  Assembling sparse matrix "
                f"({assembly_repeats} runs)..."
            )

            sparse_matrix, sparse_assembly_time = (
                assemble_sparse_matrix(
                    elements,
                    n_nodes,
                    assembly_repeats,
                )
            )

            print(
                f"  Assembly - Dense: "
                f"{dense_assembly_time:.4f}s, "
                f"Sparse: {sparse_assembly_time:.4f}s"
            )

            print(
                f"  Assembly speedup: "
                f"{dense_assembly_time / sparse_assembly_time:.1f}x"
            )

            # Benchmark the other matrix operations
            result = benchmark_operations.run(
                dense_matrix,
                sparse_matrix,
                n_nodes,
                matvec_repeats,
                1,
            )

            result["dense_assembly_time"] = dense_assembly_time
            result["sparse_assembly_time"] = sparse_assembly_time

            # Convert NumPy values to normal Python values
            for key, value in result.items():
                if hasattr(value, "item"):
                    result[key] = value.item()
                elif not isinstance(
                    value,
                    (int, float, str, bool),
                ):
                    result[key] = float(value)

            results.append(result)

            print()

        except FileNotFoundError:
            print(f"  File {mesh_file} not found, skipping...")
            continue

        except Exception as error:
            print(f"  Error processing {mesh_file}: {error}")
            continue

    return results


def plot_results(results):
    """Create the dense-versus-sparse comparison plots."""

    if not results:
        print("No results to plot!")
        return

    plt.figure(figsize=(12, 12))

    n_nodes = [result["n_nodes"] for result in results]

    # Memory usage
    axis_1 = plt.subplot(3, 2, 1)

    dense_memory = [
        result["dense_memory"] for result in results
    ]
    sparse_memory = [
        result["sparse_memory"] for result in results
    ]

    axis_1.loglog(
        n_nodes,
        dense_memory,
        "o-",
        label="Dense",
    )
    axis_1.loglog(
        n_nodes,
        sparse_memory,
        "s-",
        label="Sparse",
    )

    axis_1.set_xlabel("Number of Nodes")
    axis_1.set_ylabel("Memory Usage (MB)")
    axis_1.set_title("Memory Usage Comparison")
    axis_1.legend()
    axis_1.grid(True, alpha=0.3)

    # Matrix-vector multiplication
    axis_2 = plt.subplot(3, 2, 2)

    dense_matvec = [
        result["dense_matvec_time"] for result in results
    ]
    sparse_matvec = [
        result["sparse_matvec_time"] for result in results
    ]

    axis_2.loglog(
        n_nodes,
        dense_matvec,
        "o-",
        label="Dense",
    )
    axis_2.loglog(
        n_nodes,
        sparse_matvec,
        "s-",
        label="Sparse",
    )

    axis_2.set_xlabel("Number of Nodes")
    axis_2.set_ylabel("Time (seconds)")
    axis_2.set_title("Matrix × Vector Time")
    axis_2.legend()
    axis_2.grid(True, alpha=0.3)

    # Assembly time
    axis_3 = plt.subplot(3, 2, 3)

    dense_assembly = [
        result["dense_assembly_time"] for result in results
    ]
    sparse_assembly = [
        result["sparse_assembly_time"] for result in results
    ]

    axis_3.loglog(
        n_nodes,
        dense_assembly,
        "o-",
        label="Dense",
    )
    axis_3.loglog(
        n_nodes,
        sparse_assembly,
        "s-",
        label="Sparse",
    )

    axis_3.set_xlabel("Number of Nodes")
    axis_3.set_ylabel("Time (seconds)")
    axis_3.set_title("Matrix Assembly Time")
    axis_3.legend()
    axis_3.grid(True, alpha=0.3)

    # Linear-system solution
    axis_4 = plt.subplot(3, 2, 4)

    dense_solve = [
        result["dense_solve_time"] for result in results
    ]
    sparse_solve = [
        result["sparse_solve_time"] for result in results
    ]

    axis_4.loglog(
        n_nodes,
        dense_solve,
        "o-",
        label="Dense",
    )
    axis_4.loglog(
        n_nodes,
        sparse_solve,
        "s-",
        label="Sparse",
    )

    axis_4.set_xlabel("Number of Nodes")
    axis_4.set_ylabel("Time (seconds)")
    axis_4.set_title("Linear System Solve Time")
    axis_4.legend()
    axis_4.grid(True, alpha=0.3)

    # Speedup factors
    axis_5 = plt.subplot(3, 2, 5)

    matvec_speedup = [
        dense / sparse
        for dense, sparse in zip(
            dense_matvec,
            sparse_matvec,
        )
    ]

    assembly_speedup = [
        dense / sparse
        for dense, sparse in zip(
            dense_assembly,
            sparse_assembly,
        )
    ]

    solve_speedup = [
        dense / sparse
        for dense, sparse in zip(
            dense_solve,
            sparse_solve,
        )
    ]

    plot_colors = (
        plt.rcParams["axes.prop_cycle"].by_key()["color"]
    )

    axis_5.loglog(
        n_nodes,
        matvec_speedup,
        "o-",
        label="Matrix × Vector",
        color=plot_colors[2],
    )

    axis_5.loglog(
        n_nodes,
        assembly_speedup,
        "s-",
        label="Assembly",
        color=plot_colors[3],
    )

    axis_5.loglog(
        n_nodes,
        solve_speedup,
        "v-",
        label="Solve",
        color=plot_colors[4],
    )

    axis_5.set_xlabel("Number of Nodes")
    axis_5.set_ylabel("Speedup Factor")
    axis_5.set_title("Performance Speedup (Sparse vs Dense)")
    axis_5.legend()
    axis_5.grid(True, alpha=0.3)

    # Sparsity
    axis_6 = plt.subplot(3, 2, 6)

    sparsity = [
        result["sparsity"] for result in results
    ]

    axis_6.semilogx(
        n_nodes,
        sparsity,
        "o-",
        color=plot_colors[5],
    )

    axis_6.set_xlabel("Number of Nodes")
    axis_6.set_ylabel("Sparsity (%)")
    axis_6.set_title("Matrix Sparsity")
    axis_6.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Mesh files used for the comparison
    mesh_files = [
        "mesh080.msh",
        "mesh040.msh",
        "mesh020.msh",
        "mesh010.msh",
    ]

    # Download a mesh only if it is not already present
    for filename in mesh_files:
        if not os.path.isfile(filename):
            print(f"Downloading {filename}...")

            url = (
                "https://github.com/TUDelft-MUDE/"
                "source-files/raw/main/file/PA2.2/"
                + filename
            )

            urlretrieve(url, filename)

    # Plot the meshes
    mesh_utils.plot_meshes(mesh_files)

    # Run the performance comparisons
    results = run_performance_comparison(mesh_files)

    # Plot the performance results
    plot_results(results)