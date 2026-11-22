# Testing matrix type
# For QR: Identity Matrix, Dense matrix, tall matrix (over-determined/least square), Hilber matrix (ill-conditioned), tridiagonal, rank deficit

# Packages
using LinearAlgebra
using Random
using DelimitedFiles
using TypedMatrices

# include the linear algebra coded from scratch
include("gauss_elm.jl")
include("lu_gauss.jl")
include("cholesky_dec.jl")
include("qr_solver.jl")
include("svd_solver.jl")

# Seed the random number generation
Random.seed!(1)

# Random matrix generation
function test_mat(n,input)
         if input == "r"
            A = randn(n,n)
         elseif input == "t"
                A = Matrix(Toeplitz(n))
         elseif input == "w"
                A = Matrix(Wilkinson(n))
         elseif input == "h"
                A = Matrix(Hilbert(n))
         elseif input == "c"
                A = Matrix(Cauchy(n))
         elseif input == "chol"
                A = randn(n,n)
                A = A'*A + I*1e-3
         elseif input == "i"
                A = Matrix(1.0I,n,n)
         elseif input == "tall"
                A = randn(n, div(n, 2))
         elseif input == "broad"
                A = randn(div(n, 2), n)
         elseif input == "low_rank"
                r = 10
                U = randn(n, r)
                V = randn(2*n, r)
                A = U*V'
         else
         end

         X = randn(size(A,2))
         B = A*X

         return A, B
end

# Solution using Linear Algebra Package
function solve_lu(A,B, solver_type, input)
         isbroad = false
	 if solver_type == "lu" || solver_type == "gauss"
            F = lu(A)
         elseif solver_type == "chol"
                F = cholesky(A)
         elseif solver_type == "qr"
                if input == "broad"
                   X = A \ B
                   isbroad = true
                   return X
                elseif input == "low_rank"
                    X = A \ B
                    isbroad = true
                    return X
                else
                F = qr(A)
                end 
         elseif solver_type == "svd"
                F = svd(A)
                X = F.V * Diagonal(1 ./ F.S) * F.U' * B 
                return X
         else

         end
         
         if isbroad == false
            println("is broad false")
            X = F \ B
            return X
         end
end

# Test function
function test(dmsn, test_max, solver_type, input, stepsize)

         iter = 0 
         #stepsize = 50
         dmsn0 = dmsn

         while dmsn <= test_max
               iter = iter + 1
               # Matrix Generation using Randn Package
               A, B = test_mat(dmsn, input)

               # Matrix solution using Linear Algebra Packagae
                  t = @elapsed begin
                  X_LA = solve_lu(A,B, solver_type, input)
                  end
                  sol_norm = norm(A*X_LA-B)
                  rel_norm = sol_norm/norm(B)

               if solver_type == "gauss"
               
               # Gauss_ELM
               t_elm = @elapsed begin 
               X_ELM, A, B = gauss_elm(A, B)
               end
               sol_norm_elm = norm(A*X_ELM - B)
               rel_sol_norm_elm = sol_norm_elm/norm(B)

               error_max = maximum(X_LA - X_ELM).^2
               rel_error = norm(X_ELM - X_LA)/norm(X_LA)
           
               elseif solver_type == "lu"
               
               # lu_gauss
               t_elm = @elapsed begin 
               X_ELM, L, A0, P0= lu_gauss(A, B)
               end
               sol_norm_elm = norm(A*X_ELM - B)
               rel_sol_norm_elm = sol_norm_elm/norm(B)

               error_max = maximum(X_LA - X_ELM).^2
               rel_error = norm(X_ELM - X_LA)/norm(X_LA)

               elseif solver_type == "chol"

               # cholesky decomposition
               t_elm = @elapsed begin 
               L0, U0, X_ELM = cholesky_dec(A, B)
               end
               sol_norm_elm = norm(A*X_ELM - B)
               rel_sol_norm_elm = sol_norm_elm/norm(B)

               error_max = maximum(X_LA - X_ELM).^2
               rel_error = norm(X_ELM - X_LA)/norm(X_LA)

               elseif solver_type == "qr"

               # qr decomposition
               t_elm = @elapsed begin 
               X_ELM = qr_solver(A, B)
               end
               sol_norm_elm = norm(A*X_ELM - B)
               rel_sol_norm_elm = sol_norm_elm/norm(B)

               error_max = maximum((X_LA - X_ELM).^2)
               rel_error = norm(X_ELM - X_LA)/norm(X_LA)

               elseif solver_type == "svd" 

               # svd decomposition
               t_elm = @elapsed begin 
               X_ELM,iter_QR = svd_solver(A, B)
               end
               sol_norm_elm = norm(A*X_ELM - B)
               rel_sol_norm_elm = sol_norm_elm/norm(B)

               error_max = maximum((X_LA - X_ELM).^2)
               rel_error = norm(X_ELM - X_LA)/norm(X_LA)

               else
               end
               open("svd_txt_broad.txt", "a") do io
                    writedlm(io, [dmsn       sol_norm         rel_norm         t      "|"     sol_norm_elm         rel_sol_norm_elm        t_elm       error_max            rel_error     cond(A)     iter_QR], '\t')
               end
               println("Matrix of $dmsn evaluated")
#                  dmsn = (iter+1)*dmsn0
                   dmsn = dmsn + stepsize
         end
end


open("svd_txt_broad.txt","w") do io
     writedlm(io, ["Dimension"            "Norm_LA"            "Rel_norm_LA"           "Time(sec)_LA"        "|"     "Norm"          "Rel_norm"         "Time(sec)"       "max_squared_error"           "rel_error"              "k(A)"     "iter_QR"], '\t')
end


function condition(dmsn, stepsize)
    
         while dmsn <= 1500
               A,B = test_mat(dmsn, "h")
               open("cond_txt.txt", "a") do io
                     writedlm(io, [dmsn      cond(A)], '\t')
               end
               dmsn = dmsn + stepsize
         end
end
