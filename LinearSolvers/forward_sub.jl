# This program provides the implemenation of forward substitution
# Used to deterimine the unknown variabel AX = B
# A is an upper triangular matrix
# Added division by diagonal element

function forward_sub(A::AbstractMatrix{<:Number}, B::AbstractVector{<:Number})
    A = Float64.(A);
    B = Float64.(B);
    no_coln =  size(A,2);
    X = zeros(Float64, no_coln);
    for i=1:no_coln
        X[i] = (B[i] - sum(A[i,1:i-1] .*X[1:i-1])) / A[i,i];
    end
return X
end

