# This program takes matrix A 
# Decomposes the matrix U and V
# sigma variance matrix
# include the file for QR decomposition
# It will calcuate the eigen values and eigen vectors iterativley

include("qr_hm.jl")

function lt_diag(A::AbstractMatrix{<:Number}) 
        A = Float64.(A);
   i_coln = size(A,2);
   norm_d = Float64[];
      ltd = false
   for k = 1:i_coln-1
       temp = sqrt(sum(A[k+1:end,k].^2));
       push!(norm_d, temp)
   end

   if i_coln == 1
      ltd = true;
   else
      if maximum(norm_d) <= 1e-8
         ltd = true;
      end
   end
return ltd
end

function svd_dec(A::AbstractMatrix{<:Number})
    A = Float64.(A);
    i_rows = size(A,1);
    j_coln = size(A,2);
    isbroad =  false

    # determine matrix A is broad
    if j_coln > i_rows
       isbroad = true
    end

    if isbroad == false
        At = zeros(j_coln, i_rows);
        Am = zeros(j_coln, j_coln);
    else
        At = zeros(j_coln, i_rows)
        Am = zeros(i_rows, i_rows)
    end
    # Transpose A
    if isbroad == false
       for k = 1:j_coln
           for kk = 1:i_rows
               At[k,kk] = A[kk,k];
           end
       end
    else
        for k = 1:i_rows
            for kk = 1:j_coln
                At[kk,k] = A[k,kk]
            end
        end 
    end
    #At = A'
    # Matrix multiplication
    if isbroad == false
       for k = 1:j_coln
           for kk = 1:j_coln
               Am[k,kk] = sum(At[k,:].*A[:,kk]);
           end
       end  
    else
        for k = 1:i_rows
           for kk = 1:i_rows
               Am[k,kk] = sum(A[k,:].*At[:,kk]);
           end
        end
    end

    # QR iteratively for eigen value and eigen vector
    # Am0 is updated to convert it into diagonal matrix
    A_iter =  Am;
    ltd = false;

    if isbroad == false
       eigvecs = zeros(j_coln, j_coln)
    else
       eigvecs =zeros(i_rows, i_rows)
    end 

    if isbroad == false
       for k = 1:j_coln                       #i_vector = I
           eigvecs[k,k] = 1.0;
       end
    else
       for k = 1:i_rows
           eigvecs[k,k] = 1.0
       end
    end
    iter = 0
    while ltd == false
          iter = iter + 1
          ltd  = lt_diag(A_iter);
    # Initialize the Q0 as Identity matrix
          Q, R = qr_hm(A_iter);
    # update Am0 
        A_iter =  R*Q;
    # calculate i_vector
        eigvecs = eigvecs*Q;
    end
   
    # SVD construction
    eig_size =  size(A_iter,2);
    eigval = zeros(eig_size);

    for k = 1:eig_size
        eigval[k] = A_iter[k,k];
    end

    idx = sortperm(eigval; rev=true)
    eigval = eigval[idx];
    eigvecs = eigvecs[:, idx];
    sigma = zeros(eig_size, eig_size);

    for k = 1:eig_size
        if eigval[k] < -1e-12
            sigma[k,k] = 0.0
        else
            sigma[k,k] = sqrt(max(eigval[k],0))
        end
    end

   for j = 1:size(eigvecs,2)
       eigvecs[:,j] = eigvecs[:,j] ./ sqrt(sum(eigvecs[:,j].^2))
   end
   
   V = eigvecs
   if isbroad == false
      U = zeros(size(A,1), size(V,2))
   else
      U = zeros(size(A,2), size(V,2))
   end

   for k = 1:eig_size
       if sigma[k,k] > 1e-12
          if isbroad == false
          U[:,k] = (A*V[:,k])./sigma[k,k]
          else
          U[:,k] = (A'*V[:,k])./sigma[k,k]
          end
       end
   end
if isbroad == false
   return U, sigma, V, iter
else
   return V, sigma, U, iter
end
end
