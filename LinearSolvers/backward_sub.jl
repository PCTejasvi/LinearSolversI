# This program provides the implemenation of baackward substitution
# Used to deterimine the unknown variabel AX = B
# A is an upper triangular matrix

function backward_sub(A::AbstractMatrix{<:Number}, B::AbstractVector{<:Number})
    A = Float64.(A);
    B = Float64.(B);
    no_coln =  size(A,2);
    X = zeros(Float64, no_coln);
    for i = no_coln:-1:1
        if A[i,i] <= 1e-12
#           println("Diagonal entry is zero $i")
        end
        X[i] = (B[i] - sum(A[i,i+1:end] .* X[i+1:end])) / A[i,i]
    end
return X
end

