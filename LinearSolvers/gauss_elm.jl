# Gaussian elimination
# This program provides the solution for AX = B
# Program accepts matrix A and vector B
# Returns solution vector X reduced A matrix and B Vector

function gauss_elm(A::AbstractMatrix{<:Number}, B::AbstractVector{<:Number})
        A = Float64.(A)
        B = Float64.(B) 
	no_rows = size(A,1)
    no_columns = size(A,2)

    # Check dimensions
    if no_rows != no_columns || no_columns != length(B)
        println("A is not a square matrix - no inversion!!")
        return 
    end

    # Forward elimination
    for c = 1:no_columns-1
        # Partial pivoting: find largest element below pivot
        maxval, index = findmax(abs.(A[c+1:end,c]))
        index = index + c
		
        if maxval >= abs(A[c,c])
            # Swap rows in A
            temp_row = A[c,:]
            A[c,:] = A[index,:]
            A[index,:] = temp_row
            # Swap entries in B
            temp_row_B = B[c]
            B[c] = B[index]
            B[index] = temp_row_B
        end
		
		# Matrix conditions
		if abs(A[c,c]) <= 1e-12
			println("Ill-conditioned system")
			return
		end
		
        # Eliminate entries below pivot
        for r = c+1:no_rows
            factor = A[r,c] / A[c,c]                  # multiplier
            A[r,:] = A[r,:] - (factor .* A[c,:])      # update row r of A
            B[r]   = B[r]   - (factor * B[c])         # update entry r of B
        end
    end

    # Backward substitution
    X = zeros(Float64, no_rows)
    for i = no_rows:-1:1
        X[i] = (B[i] - sum(A[i,i+1:end] .* X[i+1:end])) / A[i,i]
    end

    return X, A, B
end


