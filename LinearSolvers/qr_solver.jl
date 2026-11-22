# This porgram uses the QR decomposition
# Solves for X with input matrix A and paramter B
# Uses QR - Housholder method 
# Uses the Backward subsitution
 
include("qr_hm.jl")
include("backward_sub.jl")
include("forward_sub.jl")

function qr_solver(A::AbstractMatrix{<:Number}, B::AbstractVector{<:Number})
    A = Float64.(A);
    B = Float64.(B);
    X = [];
    # check number of column equals to rows in B
    r_rows = size(A,1);
    j_coln = size(A,2); #added correction 08/20/2026

    B_rows = size(B,1);
   
   isbroad = false 
   if j_coln > r_rows
      isbroad = true
   end

   if isbroad == false
      Q, R = qr_hm(A); 

      # Q*R*X = B --> R*X = Q^-1 * B --> R*X = Q'*B
      Bnew = Q'*B;
      X = backward_sub(R, Bnew)
   else
      Q, R  = qr_hm(A')
      #println("Broad Matrix")
      L = R'
      Q = Q'
      # LQX = B --> QX = y --> Ly = B
      y1 = forward_sub(L[:,1:size(L,1)], B)
      y = vcat(y1, zeros(size(Q,1) - length(y1))) 
      X = Q'*y
   end
   return X
end
