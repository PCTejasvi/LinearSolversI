# Solves AX = B cholesky decomposition
# Program returns upper and lower triangular matrix
# It returns vector X

function cholesky_dec(A::AbstractMatrix{<:Number}, B::AbstractVector{<:Number})
	
	no_rows = size(A,1);
    no_columns = size(A,2);
	
    # Check dimensions of matrix and input vector
    if no_rows != no_columns || no_columns != length(B) 
        println("A is not a square matrix - no inversion!!")
        return 
    end
	
	# Check A == A' 
	# convert into transpose by flipping rows into column
	A_transpose = zeros(no_rows, no_columns);
	for k = 1:no_columns
		for kk = 1:no_rows
		A_transpose[k,kk] = A[kk,k];
		end
	end
	
	if A_transpose != A
		println("Matrix is not symmetry - no cholesky decomposition")
		return
	end
	
	# Initialize the lower triangular matrix
	L = zeros(no_rows, no_columns);
	for k = 1:no_rows
		for kk = 1:k
			# Compute the sum
			s = 0.0
			if kk == 1
				s = 0.0;
			else
				for kkk = 1:kk-1
					s = s + L[k,kkk] * L[kk,kkk]
				end
			end
			
			if  k == kk
				# Calculate the diagonal elements
				if A[k,k] - s <= 1.0e-12
					println("Matrix is badly conditioned - no cholesky decomposition")
					return
				else
					L[k,k] = sqrt(A[k,k] - s)
				end
			else
				# Calculate the off-diagonal elements
				L[k,kk] = (A[k,kk] - s)/L[kk,kk]
			end
		end
	end
	#L(L'X) = B
	#L'x = y
	#Ly = B
	U = zeros(no_rows, no_columns);
	for k = 1:no_columns
		for kk = 1:no_rows
		U[k,kk] = L[kk,k];
		end
	end
	
	# Forward substitution
	n = length(B)
    y = zeros(Float64, n)
    for i in 1:n
        y[i] = (B[i] - sum(L[i,1:i-1] .* y[1:i-1])) / L[i,i]
    end
	
	# Backward substitution
	n = length(y)
    x = zeros(Float64, n)
    for i in n:-1:1
        x[i] = (y[i] - sum(U[i,i+1:n] .* x[i+1:n])) / U[i,i]
    end
	
   return L, U, x
    
end
