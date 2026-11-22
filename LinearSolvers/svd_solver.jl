# This porgram uses the SVD decomposition
# Solves for X with input matrix A and paramter B
 
include("svd_dec.jl")

function svd_solver(A::AbstractMatrix{<:Number}, B::AbstractVector{<:Number})
    A = Float64.(A);
    B = Float64.(B);

    # check number of column equals to rows in B
    r_rows = size(A,1);
    j_coln = size(A,2);

    B_rows = size(B,1);

   if r_rows != B_rows
      println("Matrix dimension Mismatch number of columns in A does not match with the number of rows in B")
      return
   end

   U,S,V, iter = svd_dec(A); 
   # USVtX = B 
   for k = 1:size(S,2)
       if S[k,k] <= 1e-12
          #println("Near singular matrix")
          #return
          S[k,k] = 0.0 
       else
          S[k,k] = 1/S[k,k]
       end
   end
   
   X = V*S*U'*B

   return X, iter
end
