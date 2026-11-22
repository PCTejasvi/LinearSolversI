# This program provides the solution for AX = B
# Program accepts matrix A and vector B
# Returns solution vector X, L - Lower triangular matric, reduced A as U matrix, P permutation matrix and B Vector
# Validate solution as PA = LU

function lu_gauss(A::AbstractMatrix{<:Number}, B::AbstractVector{<:Number})
    A = Float64.(A)
    B = Float64.(B)
    no_rows    = size(A,1)
    no_columns = size(A,2)

    # Check dimensions
    if no_rows != no_columns || no_columns != length(B)
        println("A is not a square matrix - no inversion!!")
        return 
    end

    # Initialize the Permutation matrix P and Lower Triangular Matrix L
    L = zeros(no_rows, no_columns)
    P = zeros(no_rows, no_columns)
    for j = 1:no_columns
        L[j,j] = 1.0
        P[j,j] = 1.0 
    end

    # Forward elimination
    @inbounds for c = 1:no_columns-1
        # Partial pivoting: find largest element below pivot
        maxval, index = findmax(abs.(A[c:end,c]))
        index = index + c - 1

        if maxval >= abs(A[c,c])
			# Swap rows in A
			temp_row_A = A[c, :]
			A[c, :] = A[index, :]
			A[index, :] = temp_row_A

			# Swap rows in P
			temp_row_P = P[c, :]
			P[c, :] = P[index, :]
			P[index, :] = temp_row_P

			# Swap rows in L (only the part already computed)
			if c > 1
				temp_row_L = L[c, 1:c-1]
				L[c, 1:c-1] = L[index, 1:c-1]
				L[index, 1:c-1] = temp_row_L
			end
        end

        # Eliminate entries below pivot
        for r = c+1:no_rows
            @inbounds factor = A[r,c] / A[c,c]                  # multiplier
            @inbounds A[r,:] = A[r,:] - (factor .* A[c,:])      # update row r of A
            @inbounds L[r,c] = factor                           # Store the multiplier  
        end
    end

    for c = 1:no_columns
        # Matrix conditions
        if abs(A[c,c]) <= 1e-12
            println("Ill-conditioned system")
            X = []
            return X, L, A, P 
        end
    end

    # Backward substitution to solve Ux = y
    # First apply permutation to B
    Bp = P * B

    # Forward substitution Ly = Bp
    y = zeros(Float64, no_rows)
    @inbounds @simd for i = 1:no_rows
        y[i] = Bp[i] - sum(L[i,1:i-1] .* y[1:i-1])
    end

    # Backward substitution Ux = y
    X = zeros(Float64, no_rows)
    @inbounds @simd for i = no_rows:-1:1
        X[i] = (y[i] - sum(A[i,i+1:end] .* X[i+1:end])) / A[i,i]
    end

    return X, L, A, P
end
