using Pkg

Pkg.activate(".")
Pkg.instantiate()

using ForwardDiff
using LinearAlgebra

# System definition
# Bus | Type  | Known   | Unknown
# 1   | Slack | V₁, δ₁  | P₁, Q₁
# 2   | PQ    | P₂, Q₂  | V₂, δ₂
# 3   | PV    | P₃, V₃  | Q₃, δ₃

# Dimension of the Jacobian matrix
# 2 * |PQ| + |PV| = 2 * 1 + 1 = 3

# Dimension of the admittance matrix
# 3 buses => 3 x 3 = 9 elements, but only 6 are non-zero
Z12 = 0.02 + 0.04im
Z13 = 0.01 + 0.03im
Z23 = 0.0125 + 0.025im

Y11 = 1 / Z12 + 1 / Z13
Y12 = Y21 = -1 / Z12
Y13 = Y31 = -1 / Z13
Y22 = 1 / Z12 + 1 / Z23
Y23 = Y32 = -1 / Z23
Y33 = 1 / Z13 + 1 / Z23

Y = [Y11 Y12 Y13;
    Y21 Y22 Y23;
    Y31 Y32 Y33]

# polar form |mag| and ∠(angle) = |Y|∠θ of the admittance matrix
Y_mag = abs.(Y)
Y_ang = angle.(Y)

# flat start
# slack - PQ - PV
V = [1.05; 1.0; 1.04]
δ = [0.0; 0.0; 0.0]

# known P and Q injections at bus 2 and 3
P_inj = [Inf, -4.0, 2.0]   # P₁, P₂, P₃
Q_inj = [Inf, -2.5, Inf]   # Q₁, Q₂, Q₃

# P injection at every bus, as a function of the state
P(V, δ) = [V[i] * sum(V[j] * Y_mag[i, j] * cos(δ[i] - δ[j] - Y_ang[i, j]) for j in 1:3)
           for i in 1:3]

Q(V, δ) = [V[i] * sum(V[j] * Y_mag[i, j] * sin(δ[i] - δ[j] - Y_ang[i, j]) for j in 1:3)
           for i in 1:3]

# Set of buses
buses = [2, 3]   # non-slack buses (PQ + PV)

# angle argument shared by every term
a(δ, i, j) = δ[i] - δ[j] - Y_ang[i, j]

# ∂Pᵢ/∂δⱼ
function dPdδ(V, δ, i, j)
    if i == j
        return -sum(V[i] * V[k] * Y_mag[i, k] * sin(a(δ, i, k)) for k in eachindex(V) if k != i)
    else
        return V[i] * V[j] * Y_mag[i, j] * sin(a(δ, i, j))
    end
end

# ∂Pᵢ/∂Vⱼ
function dPdV(V, δ, i, j)
    if i == j
        return sum(V[k] * Y_mag[i, k] * cos(a(δ, i, k)) for k in eachindex(V)) +
               V[i] * Y_mag[i, i] * cos(a(δ, i, i))
    else
        return V[i] * Y_mag[i, j] * cos(a(δ, i, j))
    end
end

# ∂Qᵢ/∂δⱼ
function dQdδ(V, δ, i, j)
    if i == j
        return sum(V[i] * V[k] * Y_mag[i, k] * cos(a(δ, i, k)) for k in eachindex(V) if k != i)
    else
        return -V[i] * V[j] * Y_mag[i, j] * cos(a(δ, i, j))
    end
end

# ∂Qᵢ/∂Vⱼ
function dQdV(V, δ, i, j)
    if i == j
        return sum(V[k] * Y_mag[i, k] * sin(a(δ, i, k)) for k in eachindex(V)) +
               V[i] * Y_mag[i, i] * sin(a(δ, i, i))
    else
        return V[i] * Y_mag[i, j] * sin(a(δ, i, j))
    end
end

# ─────────────────────────────────────────────────────────────────────────────
# Index bookkeeping: which buses contribute which equations/unknowns.
# Build once with PFIndex(pq_buses=..., pv_buses=...) and pass it everywhere.
#
#   θ_buses (PQ ∪ PV) → unknown angle δ  → P equations (rows 1:n)  / δ columns (1:n)
#   v_buses (PQ only)  → unknown |V|      → Q equations (rows n+1:N)/ V columns (n+1:N)
#
#   n = #angle unknowns (the split point);  N = 2|PQ| + |PV| = total unknowns
#   x = [δ(θ_buses); V(v_buses)]  is the stacked unknown vector
# ─────────────────────────────────────────────────────────────────────────────
struct PFIndex
    θ_buses::Vector{Int}
    v_buses::Vector{Int}
    n::Int
    N::Int
end

function PFIndex(; pq_buses, pv_buses)
    θ_buses = vcat(pq_buses, pv_buses)
    v_buses = pq_buses
    n = length(θ_buses)
    N = n + length(v_buses)
    return PFIndex(θ_buses, v_buses, n, N)
end

# full state (V, δ) → stacked unknown vector x
pack(V, δ, idx::PFIndex) = vcat(δ[idx.θ_buses], V[idx.v_buses])

# stacked unknown vector x → full-length (V, δ); known/slack values stay fixed.
# convert to eltype(x) so ForwardDiff Duals can be stored (x is Float64 or Dual).
function unpack(x, V, δ, idx::PFIndex)
    δ_full = convert(Vector{eltype(x)}, δ)
    δ_full[idx.θ_buses] .= x[1:idx.n]
    V_full = convert(Vector{eltype(x)}, V)
    V_full[idx.v_buses] .= x[idx.n+1:idx.N]
    return V_full, δ_full
end

# power-flow residual f(x) = [Pcalc - Pspec (θ_buses); Qcalc - Qspec (v_buses)].
# P_spec/Q_spec are bus-indexed (Inf for buses without that equation).
function residual(V, δ, idx::PFIndex, P_spec, Q_spec)
    return vcat(P(V, δ)[idx.θ_buses] .- P_spec[idx.θ_buses],
        Q(V, δ)[idx.v_buses] .- Q_spec[idx.v_buses])
end

# Jacobian, N x N:  J = [dP/dδ  dP/dV;
#                        dQ/dδ  dQ/dV]
function J_analytic(V, δ, idx::PFIndex)
    J = zeros(idx.N, idx.N)
    Pr, Qr = 1:idx.n, idx.n+1:idx.N      # row ranges (P equations, Q equations)
    δc, Vc = 1:idx.n, idx.n+1:idx.N      # column ranges (∂/∂δ, ∂/∂V)

    J[Pr, δc] .= [dPdδ(V, δ, i, j) for i in idx.θ_buses, j in idx.θ_buses]   # J1
    J[Pr, Vc] .= [dPdV(V, δ, i, j) for i in idx.θ_buses, j in idx.v_buses]   # J2
    J[Qr, δc] .= [dQdδ(V, δ, i, j) for i in idx.v_buses, j in idx.θ_buses]   # J3
    J[Qr, Vc] .= [dQdV(V, δ, i, j) for i in idx.v_buses, j in idx.v_buses]   # J4
    return J
end

# Same Jacobian via ForwardDiff (autodiff of the injection function).
function J_forwarddiff(V, δ, idx::PFIndex)
    function F(x)
        V_full, δ_full = unpack(x, V, δ, idx)
        return vcat(P(V_full, δ_full)[idx.θ_buses], Q(V_full, δ_full)[idx.v_buses])
    end
    return ForwardDiff.jacobian(F, pack(V, δ, idx))
end

# Convenience methods so the old call signature still works.
J_analytic(V, δ; pq_buses, pv_buses) = J_analytic(V, δ, PFIndex(; pq_buses, pv_buses))
J_forwarddiff(V, δ; pq_buses, pv_buses) = J_forwarddiff(V, δ, PFIndex(; pq_buses, pv_buses))

let idx = PFIndex(pq_buses=[2], pv_buses=[3])
    @assert J_analytic(V, δ, idx) ≈ J_forwarddiff(V, δ, idx)
end

# ─────────────────────────────────────────────────────────────────────────────
# Newton–Raphson:  x ← x - J(x)⁻¹ f(x)  until ‖f‖ < tol
# ─────────────────────────────────────────────────────────────────────────────
function newton_raphson(V, δ, idx::PFIndex, P_spec, Q_spec;
    jacobian=J_analytic, tol=1e-8, max_iters=20, verbose=true)
    x = pack(V, δ, idx)
    for k in 0:max_iters
        V_full, δ_full = unpack(x, V, δ, idx)
        f = residual(V_full, δ_full, idx, P_spec, Q_spec)
        verbose && println("iter $k: ‖f‖ = $(norm(f))")
        norm(f) < tol && return V_full, δ_full, k
        x -= jacobian(V_full, δ_full, idx) \ f
    end
    error("Newton–Raphson did not converge in $max_iters iterations")
end

idx = PFIndex(pq_buses=[2], pv_buses=[3])
V_sol, δ_sol, iters = newton_raphson(V, δ, idx, P_inj, Q_inj; jacobian=J_analytic)
println("\nConverged in $iters iterations")
println("V = ", V_sol)
println("δ = ", δ_sol)

# final variable values 
V_final, δ_final = unpack(pack(V_sol, δ_sol, idx), V, δ, idx)
println("\nFinal variable values (unpacked):")
println("V = ", V_final)
println("δ = ", δ_final)

# Q, P at the solution
P_sol = P(V_sol, δ_sol)
Q_sol = Q(V_sol, δ_sol)
println("\nCalculated P injections at solution: ", round.(P_sol, digits=4))
println("Calculated Q injections at solution: ", round.(Q_sol, digits=4))
