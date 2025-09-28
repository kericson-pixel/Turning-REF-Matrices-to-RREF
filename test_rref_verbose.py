import numpy as np

def rref_verbose(matrix, tol=1e-10):
    A = np.array(matrix, dtype=float)
    rows, cols = A.shape
    r = 0  # row index

    print("Initial matrix:")
    print(A)
    print("-" * 40)

    for c in range(cols):
        if r >= rows:
            break

        # Find pivot
        pivot = np.argmax(np.abs(A[r:rows, c])) + r
        if abs(A[pivot, c]) < tol:
            print(f"Column {c}: No pivot (all values below tolerance)")
            continue

        if pivot != r:
            print(f"Swapping row {r} with row {pivot} to bring pivot into position")
            A[[r, pivot]] = A[[pivot, r]]
            print(A)

        # Normalize pivot row
        pivot_val = A[r, c]
        if abs(pivot_val - 1.0) > tol:
            print(f"Scaling row {r} to make pivot 1 (divide by {pivot_val})")
            A[r] = A[r] / pivot_val
            print(A)

        # Eliminate other rows
        for i in range(rows):
            if i != r and abs(A[i, c]) > tol:
                factor = A[i, c]
                print(f"Eliminating column {c} in row {i} using row {r} (subtract {factor} × row {r})")
                A[i] -= factor * A[r]
                print(A)

        r += 1
        print("-" * 40)

    print("Final RREF matrix:")
    print(np.round(A, decimals=10))
    return np.round(A, decimals=10)
    
def extract_solution(rref_matrix):
    rows, cols = rref_matrix.shape
    num_vars = cols - 1
    solution = ['free' for _ in range(num_vars)]

    for i in range(rows):
        row = rref_matrix[i]
        pivot_col = np.where(np.abs(row[:num_vars]) > 0)[0]
        if len(pivot_col) == 1:
            col = pivot_col[0]
            solution[col] = row[-1]

    return solution

# ✅ Verification Tests
def test_rref():
    tests = [
        {
            "matrix": [[1, 2, -1, -4],
                       [2, 3, -1, -11],
                       [-2, 0, -3, 22]],
            "expected_rref": [[1, 0, 0, -8],
                              [0, 1, 0, 1],
                              [0, 0, 1, -2]]
        },
        {
            "matrix": [[1, 2, 3],
                       [2, 4, 6]],
            "expected_rref": [[1, 2, 3],
                              [0, 0, 0]]
        },
        {
            "matrix": [[0, 0, 1, 3],
                       [0, 1, 0, 2],
                       [1, 0, 0, 1]],
            "expected_rref": [[1, 0, 0, 1],
                              [0, 1, 0, 2],
                              [0, 0, 1, 3]]
        }
    ]

    for i, test in enumerate(tests):
        result = rref_verbose(test["matrix"])
        expected = np.array(test["expected_rref"])
        assert np.allclose(result, expected), f"Test {i+1} failed"
        print(f"Test {i+1} passed ✅")

if __name__ == "__main__":
    test_rref()

    # Example usage
    matrix = [[1, 2, -1, -4],
              [2, 3, -1, -11],
              [-2, 0, -3, 22]]
    rref_matrix = rref(matrix)
    print("\nRREF Matrix:")
    print(rref_matrix)

    solution = extract_solution(rref_matrix)
    print("\nGeneral Solution:")
    print(solution)
