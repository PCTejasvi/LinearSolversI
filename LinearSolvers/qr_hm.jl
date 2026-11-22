# The program takes matrix A, factorizes into orthogonal
# matrix Q and upper triangular matrix
# using Householders method

function qr_hm(A::AbstractMatrix{<:Number})
          A = Float64.(A);
     i_rows = size(A,1);
     j_coln = size(A,2);
          Q = zeros(i_rows, i_rows);

          for k = 1:i_rows
             Q[k,k] = 1.0;
          end
          R = A;
     
     for k = 1:min(i_rows, j_coln)
         # Extract the vector and construct the reflection vector
              x = R[k:end,k];
         norm_x = sqrt(sum(x.^2));
             e1 = zeros(length(x));
          e1[1] = 1.0;
              v = x + sign(x[1])*norm_x*e1;
         norm_v = sqrt(sum(v.^2));
              v = v/norm_v;

         # Construct the H matrix
           I_sub =  zeros(length(x), length(x))
           for k_sub = 1:length(x)
               I_sub[k_sub, k_sub] = 1.0;
           end

         # Building H matrix
           H_sub = I_sub - 2*(v*v');
               H = zeros(i_rows, i_rows)
               for h_index = 1:i_rows
                   H[h_index, h_index] = 1.0
               end
               H[k:end, k:end] = H_sub

         # Update the Q and R matrix
           R = H*R
           Q = Q*H
     end
     return Q, R
end
