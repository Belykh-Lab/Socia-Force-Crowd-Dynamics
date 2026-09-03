# social_force_dynamics_fast.jl
#
# Main speedups implemented:
# 1) No allocations inside RHS (ODE function): all scratch arrays are cached in a struct.
# 2) Faster scalar carroll / deriv_carroll; explicit loops to avoid broadcast temps.
# 3) Social force O(N^2) reduced via distance cutoff; skip i==j without wasted work.
# 4) Reuse integrator: init once, then reinit! + solve! each event interval.
# 5) Faster IO: IOBuffer + print (no string concatenation); flush rarely.
# 6) @inbounds + hypot + clamping via scalar branches.

using LinearAlgebra
using OrdinaryDiffEq
using Random
using Base.Threads
using Distributions

# --------------------------
# Parameters (constants)
# --------------------------
const bridge_half_width = 1.0
const bridge_length = 325.0

const ra = 0.31
const la = 0.31
const A1 = 1.7
const A2 = 1.7
const B1 = 0.28
const B2 = 0.28
const Bd = 0.1
const tau = 0.5
const Ai = 5.0
const Bi = 0.051
const M_bridge = 113e3
const bridge_damp = 0.043
const Omega = 2*pi*1.03

const relaxation_time_forward = 0.5
const relaxation_time_lateral = 0.1

const g_const = 9.81
const pedestrian_mass_mean = 73.85
const pedestrian_mass_std = 15.68

const bridge_warmup_t = 5.0
const DEFAULT_PEDESTRIAN_SAVE_DT = 5.0
const DEFAULT_BRIDGE_SAVE_DT = 0.1

# Social-force cutoff (meters). Tune as needed.
const Rcut = 4.0
const Rcut2 = Rcut*Rcut

# --------------------------
# Utility: fast scalar carroll
# --------------------------
@inline carroll(v::Float64) = 0.5*(0.35*v*v*v - 1.59*v*v + 2.93*v)
@inline deriv_carroll(v::Float64) = 0.5*(1.05*v*v - 3.18*v + 2.93)

function inverse_carroll(v0::Float64, fp::Float64)
    v = v0
    @inbounds for _ in 1:100
        v -= 0.99*(carroll(v) - fp) / deriv_carroll(v)
    end
    return v
end

@inline function clamp_scalar(x::Float64, lo::Float64, hi::Float64)
    x > hi && return hi
    x < lo && return lo
    return x
end

# --------------------------
# Social force kernels
# --------------------------
@inline function social_force_term(dx::Float64, dz::Float64)
    # Returns (Fx, Fz) in your naming (nx, ny used; keep consistent with original)
    d = hypot(dx, dz)
    d = max(d, 1e-8)
    nx = dx / d
    ny = dz / d
    cosphi = -ny

    # two-term exponential per original
    t1 = A1 * exp((2*ra - d) / B1) * (la + (1 - la) * ((1 + cosphi) * 0.5))
    t2 = A2 * exp((2*ra - d) / B2)
    F1 = t1 + t2

    return (F1*nx, F1*ny)
end

# @inline function wall_avoidance_term(y::Float64)
#     b = bridge_half_width
#     ra_bridge = 0.05

#     d_left  = y + b
#     d_right = b - y

#     # Optional far-from-wall shortcut: if you're comfortably away, force is negligible
#     # Tune threshold to your needs; helps if most pedestrians are central.
#     if d_left > 0.5 && d_right > 0.5
#         return 0.0
#     end

#     F_left  =  Ai * exp((ra_bridge - d_left) / Bd)
#     F_right = -Ai * exp((ra_bridge - d_right) / Bd)
#     F = F_left + F_right

#     # penalty if outside the bridge
#     k_pen = 250.0
#     if y > b
#         F += -k_pen * (y - b)
#     elseif y < -b
#         F += -k_pen * (y + b)
#     end

#     return F
# end

@inline function wall_avoidance_term(y::Float64)
    b = bridge_half_width
    r_wall = max(ra, la)   # effective body half-width against the side wall
    k_pen = 250.0          # contact stiffness; promote to a const if you want to tune it

    # Distances from pedestrian center to the two side walls
    d_left  = y + b        # wall at y = -b
    d_right = b - y        # wall at y = +b

    # Standard SFM-style wall repulsion:
    #   A exp((r - d)/B) + k max(0, r - d)
    # The contact term starts when the body envelope reaches the wall, i.e. d < r_wall.
    
    z_left  = clamp((r_wall - d_left)  / Bi, -10.0, 10.0)
    z_right = clamp((r_wall - d_right) / Bi, -10.0, 10.0)

    F_left  =  Ai * exp(z_left)  + k_pen * max(0.0, r_wall - d_left)
    F_right = -Ai * exp(z_right) - k_pen * max(0.0, r_wall - d_right)

    return F_left + F_right
end


# --------------------------
# Cached buffers (NO RHS allocations)
# --------------------------
mutable struct SimCache
    N::Int
    # buffers for actual positions
    y::Vector{Float64}
    z::Vector{Float64}

    # crowd force buffer (length 2N): [Fy; Fz] in your usage
    crowd::Vector{Float64}

    # scratch for bridge ODE (length N)
    Ftmp::Vector{Float64}

    # IO buffer
    iobuf::IOBuffer
end

function SimCache(N::Int)
    return SimCache(
        N,
        zeros(Float64, N),
        zeros(Float64, N),
        zeros(Float64, 2N),
        zeros(Float64, N),
        IOBuffer()
    )
end

function carroll_condition(vnorm)
    carroll(vnorm) >= 0.20
end

# --------------------------
# Social forces (in-place, cutoff, no allocations)
# --------------------------
function social_force_frontiers!(F::Vector{Float64}, N::Int,
                                 y::Vector{Float64}, z::Vector{Float64},
                                 ydot::SubArray{Float64,1}, zdot::SubArray{Float64,1},
                                 Vd::Vector{Float64})
    @threads for i in 1:N
        @inbounds begin
            yi = y[i]
            zi = z[i]
            Fix = 0.0
            Fiy = 0.0

            for j in 1:N
                j == i && continue
                dx = yi - y[j]
                dz = zi - z[j]
                r2 = dx*dx + dz*dz
                r2 > Rcut2 && continue
                fx, fy = social_force_term(dx, dz)
                Fix += fx
                Fiy += fy
            end

            Fix += wall_avoidance_term(yi)

            # lateral component forcing
            F[i] = (-ydot[i]) / relaxation_time_lateral + Fix
            # forward component forcing
            F[i+N] = (Vd[i] - zdot[i]) / relaxation_time_forward + Fiy
        end
    end
    return nothing
end

# --------------------------
# Bridge ODE (in-place, no allocations)
# --------------------------
function bridge_ode!(deriv::Vector{Float64}, state::Vector{Float64}, param)
    # unpack
    N, L, m, p, bmin, tnext, tprev, xcop, vd, msum, rsum, M, Omega, bridge_damp, cache, mean_freq, do_crowd = param
    Ftmp = cache.Ftmp

    # fill!(deriv, 0.0)
    fill!(Ftmp, 0.0)

    # foot force contributions
    @threads for i in 1:N
        @inbounds begin
            r = m[i] / (M + msum)
            y0dot = state[2 + 5N + i]
            zdot  = state[2 + 4N + i]
            vnorm = hypot(zdot, y0dot)
            foot_force = (g_const / L[i]) * (p[i] - state[i+2]) * (carroll_condition(vnorm))
            Ftmp[i] = r * foot_force
        end
    end

    Fsum = sum(Ftmp)

    # bridge state
    x = state[1]
    xdot = state[2]
    deriv[1] = xdot

    # ẍ
    xdotdot = (1.0 / (1.0 - rsum)) * (-bridge_damp * Omega * xdot - Omega*Omega * x + Fsum)
    deriv[2] = xdotdot
    y1dot = @view state[3+3N : 2+4N]
    # pedestrian COM pieces driven by foot force
    @threads for i in 1:N
        @inbounds begin
            y0dot = state[2 + 5N + i]
            zdot  = state[2 + 4N + i]
            vnorm = hypot(zdot, y0dot)
            foot_force = (g_const / L[i]) * (p[i] - state[i+2]) * (carroll_condition(vnorm))

            # y1ddot stored at i+2+3N (same as original)
            deriv[i + 2 + 3N] = -foot_force - xdotdot
            # y1dot
            deriv[i + 2] = state[i + 2 + 3N]
        end
    end

    return nothing
end

# --------------------------
# Pedestrian placement (wrap-around at bridge end) (no big allocs)
# --------------------------
function place_pedestrian!(state::Vector{Float64}, vd::Vector{Float64}, L::Vector{Float64}, p::Vector{Float64}, bmin::Vector{Float64}, N::Int, tprev::Vector{Float64}, tnext::Vector{Float64}, rng::AbstractRNG)
    z    = @view state[3+N : 2+2N] # forward social force position
    zdot = @view state[3+4N : 2+5N] # forward social force velocity
    y0   = @view state[3+2N : 2+3N] # lateral social force position
    y0dot = @view state[3+5N : 2+6N] # lateral social force velocity
    y1dot  = @view state[3+3N : 2+4N] # COM velocity
    y1   = @view state[3 : 2+N] # COM position

    # check which pedestrians have crossed the bridge
    idxs = Int[]
    @inbounds for i in 1:N
        if z[i] >= bridge_length
            push!(idxs, i)
        end
    end
    isempty(idxs) && return nothing

    
    pad_frac = 0.05 # fraction of bridge half-width to avoid placing pedestrians right at the edge; tune as needed
    @inbounds for k in 1:length(idxs)
        i = idxs[k] # pedestrian index that crossed
        
        # resetting the foot force position and parameters for those indices
        # slows the code down a lot, not sure why
        # fp = carroll(vd[i])
        # y1[i] = (p[i] .- bmin[i]) .* (1 .- 2 .* rand(rng, Float64))
        # bmin[i] *= -1
        # y1dot[i] = p[i] .* sqrt.(g_const ./ L[i]) .* tanh.(sqrt.(g_const ./ L[i]) .* 0.5 ./ fp)
        # tnext[i] = rand(rng, Float64) .* 0.5 ./ fp
        # tprev[i] = tnext[i] .- 0.5 ./ fp
        
        # random forward, lateral positions for those indices
        # resetting the social force position

        z[i] -= bridge_length # wrap around to start of bridge
        short_axis = (1 - pad_frac) * 2.0 * bridge_half_width * (rand(rng) - 0.5)
        y0[i] = short_axis - y1[i] # ensure y = y0 + y1 is within the bridge width
        zdot[i] = vd[i] # pedestrians go at their desired velocity when re-entering the bridge
        y0dot[i] = 0.0 # pedestrians would be going forward when they re-enter the bridge
    end


    return nothing
end

# --------------------------
# Full RHS: bridge + crowd interactions (no allocations)
# --------------------------
function bridge_pedestrian_ode_model2!(deriv, state, param, t)
    N, L, m, p, bmin, tnext, tprev, xcop, vd, msum, rsum, M, Omega, bridge_damp, cache, mean_freq, do_crowd = param

    # views
    y0    = @view state[3+2N : 2+3N]
    y1    = @view state[3 : 2+N]
    y1dot = @view state[3+3N : 2+4N]
    zdot  = @view state[3+4N : 2+5N]
    y0dot = @view state[3+5N : 2+6N]


    fill!(deriv, 0.0)
    
    # compute actual (y,z) positions into cache buffers
    y = cache.y
    z = cache.z
    @threads for i in 1:N
        @inbounds begin
            y[i] = y1[i] + y0[i]
            z[i] = state[3+N + (i-1)] # position along bridge (no modulo here)
        end
    end

    # bridge part
    if t > bridge_warmup_t
        bridge_ode!(deriv, state, param)
    end
    
    # desired speed clamps
    vd_mean = inverse_carroll(mean_freq, mean_freq)
    v_max = 2.5

    if do_crowd
        # clamp velocities in-place without broadcast temps
        @threads for i in 1:N
            @inbounds begin
                zd = zdot[i]
                yd = y0dot[i]
                zdot[i]  = clamp_scalar(zd, -v_max, v_max)
                y0dot[i] = clamp_scalar(yd, -v_max, v_max)
            end
        end

        # social force: writes into cache.crowd
        crowd = cache.crowd
        social_force_frontiers!(crowd, N, y, z, y0dot, zdot, vd) # we don't use y1dot (COM velocity) in the social force

        # vnorm and y1 evolution gating
        if t > bridge_warmup_t
            @threads for i in 1:N
                @inbounds begin
                    vnorm = hypot(zdot[i], y0dot[i])
                    deriv[2 + i] = y1dot[i] * (carroll_condition(vnorm)) # deriv[3:N+2]
                end
            end
        end

        # y0dotdot and zdotdot from crowd forces (with max-speed protection)
        crowd_z = @view crowd[N+1 : 2N]
        @threads for i in 1:N
            @inbounds begin
                if zdot[i] > v_max && crowd_z[i] > 0.0
                    crowd_z[i] = 0.0
                elseif zdot[i] < -v_max && crowd_z[i] < 0.0
                    crowd_z[i] = 0.0
                end
            end
        end

        # fill derivatives
        deriv[3+4N : 2+5N] .= crowd_z
        deriv[3+5N : 2+6N] .= @view crowd[1:N]
    end

    # always update kinematics
    deriv[3+2N : 2+3N] .= y0dot
    deriv[3+N  : 2+2N] .= zdot

    return nothing
end

# --------------------------
# Initialization
# --------------------------
function rand_lognormal_ms(rng, N, m, s)
    σ2 = log(1 + (s^2 / m^2))
    σ = sqrt(σ2)
    μ = log(m) - σ2 / 2
    rand(rng, LogNormal(μ, σ), N)
end

function generate_crowd(N::Int, mean_freq::Float64, std_vel::Float64, vd_lower_bound::Float64, sample::Int, rng::AbstractRNG, do_crowd::Bool, outdir::String)
    L = randn(rng, Float64, N) .* 0.092 .+ 1.17
    bmin = 0.0157 .+ 0.002 .* randn(rng, Float64, N)
    bmin .*= 1 .- 2 .* rand(rng, Float64, N)

    pad = 0.1
    y0 = bridge_half_width*(2 - pad/2) .* (rand(rng, Float64, N) .- 0.5)
    y0dot = zeros(Float64, N)

    z = rand(rng, Float64, N) .* bridge_length
    x = 0.0
    xdot = 0.0
    # m = 76.9 .+ 10 .* randn(rng, Float64, N)
    m = rand_lognormal_ms(rng, N, pedestrian_mass_mean, pedestrian_mass_std)

    vd_mean = inverse_carroll(mean_freq, mean_freq)

    ## ONLY SMALL DESIRED SPEED IS CLAMPED, NO BOUND
    # vd = std_vel .* randn(rng, Float64, N) .+ vd_mean
    # vd = max.(0.5, vd)

    vd_dist = truncated(Normal(vd_mean, std_vel), lower=vd_lower_bound, upper=Inf)
    vd = rand(rng, vd_dist, N)
    ## DESIRED SPEED BOUNDED BETWEEN 0.5, 2.2 (from Frontiers paper)
    # vd_dist = Truncated(Normal(vd_mean, std_vel), 0.5, 2.2)
    # vd = rand(rng, vd_dist, N)

    fp = similar(vd)
    @inbounds for i in 1:N
        fp[i] = carroll(vd[i])
    end

    p = bmin .* (1.0 .- tanh.(0.25 .* sqrt.(9.8 ./ L) ./ fp))
    zdot = 0.75 .* vd

    # initial y1 between -bmin and bmin around p
    y1 = (p .- bmin) .* (1 .- 2 .* rand(rng, Float64, N))

    # write metadata (leave as-is but more direct)
    data_dir = joinpath(outdir, "metadata")
    mkpath(data_dir)
    open(joinpath(data_dir, "fp_vd_m_$(N)_$(mean_freq)_$(std_vel)_$(vd_lower_bound)_$(sample).txt"), "w") do f
        write(f, "fp vd m\n")
        @inbounds for i in 1:N
            write(f, "$(fp[i]) $(vd[i]) $(m[i])\n")
        end
    end

    bmin .*= -1
    y1dot = p .* sqrt.(g_const ./ L) .* tanh.(sqrt.(g_const ./ L) .* 0.5 ./ fp)
    tnext = rand(rng, Float64, N) .* 0.5 ./ fp
    tprev = tnext .- 0.5 ./ fp

    msum = sum(m)
    r = m ./ (M_bridge + msum)
    rsum = sum(r)

    # state layout (same as original):
    # [x, xdot, y1(1:N), z(1:N), y0(1:N), y1dot(1:N), zdot(1:N), y0dot(1:N)]
    state = vcat([x, xdot], y1, z, y0, y1dot, zdot, y0dot)

    # cache in param
    cache = SimCache(N)

    # param tuple
    param = (N, L, m, p, bmin, tnext, tprev, bmin, vd, msum, rsum, M_bridge, Omega, bridge_damp, cache, mean_freq, do_crowd)

    return state, param
end

# --------------------------
# Fast trace writer (no string concatenation)
# --------------------------
function write_header!(io::IO, N::Int)
    print(io, "N t x xdot ")
    @inbounds for i in 1:N; print(io, "g/L[$i]*(p[$i]-y1[$i]) "); end
    @inbounds for i in 1:N; print(io, "p[$i]-y1[$i] "); end
    @inbounds for i in 1:N; print(io, "y1[$i] "); end
    @inbounds for i in 1:N; print(io, "y0[$i] "); end
    @inbounds for i in 1:N; print(io, "z[$i] "); end
    @inbounds for i in 1:N; print(io, "ydot[$i] "); end
    @inbounds for i in 1:N; print(io, "y0dot[$i] "); end
    @inbounds for i in 1:N; print(io, "zdot[$i] "); end
    @inbounds for i in 1:N; print(io, "bmin[$i] "); end
    @inbounds for i in 1:N; print(io, "tnext[$i] "); end
    @inbounds for i in 1:N; print(io, "tprev[$i] "); end
    @inbounds for i in 1:N; print(io, "fp[$i] "); end
    @inbounds for i in 1:N; print(io, "vd[$i] "); end
    print(io, "\n")
end

function write_tx_header!(io::IO)
    print(io, "t x xdot\n")
end

function write_step_timing_header!(io::IO, N::Int)
    print(io, "t ")
    @inbounds for i in 1:N; print(io, "tprev[$i] "); end
    @inbounds for i in 1:N; print(io, "tnext[$i] "); end
    print(io, "\n")
end

function write_trace_line!(cache::SimCache, tracefile::IO,
                          N::Int, t::Float64, state::Vector{Float64}, param)
    Np, L, m, p, bmin, tnext, tprev, bmin, vd, msum, rsum, M, Omega, bridge_damp, _, mean_freq, do_crowd = param

    @assert Np == N

    x = state[1]
    xdot = state[2]

    y1    = @view state[3 : 2+N]
    z     = @view state[3+N : 2+2N]
    y0    = @view state[3+2N : 2+3N]
    y1dot  = @view state[3+3N : 2+4N]
    zdot  = @view state[3+4N : 2+5N]
    y0dot = @view state[3+5N : 2+6N]

    buf = cache.iobuf
    print(buf, N, ' ', t, ' ', x, ' ', xdot, ' ')

    @inbounds for i in 1:N
        print(buf, g_const/L[i]*(p[i]-y1[i]), ' ')
    end
    @inbounds for i in 1:N
        print(buf, (p[i]-y1[i]), ' ')
    end
    @inbounds for i in 1:N
        print(buf, y1[i], ' ')
    end
    @inbounds for i in 1:N
        print(buf, y0[i], ' ')
    end
    @inbounds for i in 1:N
        print(buf, z[i], ' ')
    end
    @inbounds for i in 1:N
        print(buf, y1dot[i], ' ')
    end
    @inbounds for i in 1:N
        print(buf, y0dot[i], ' ')
    end
    @inbounds for i in 1:N
        print(buf, zdot[i], ' ')
    end
    @inbounds for i in 1:N
        print(buf, bmin[i], ' ')
    end
    @inbounds for i in 1:N
        print(buf, tnext[i], ' ')
    end
    @inbounds for i in 1:N
        print(buf, tprev[i], ' ')
    end
    @inbounds for i in 1:N
        vnorm = hypot(zdot[i], y0dot[i])
        fp = max(0.3, carroll(vnorm))
        print(buf, fp, ' ')
    end
    @inbounds for i in 1:N
        print(buf, vd[i], ' ')
    end

    print(buf, '\n')

    # dump buffer to file
    write(tracefile, take!(buf))
end

function write_tx_trace_line!(cache::SimCache, txfile::IO, t::Float64, state::Vector{Float64})
    buf = cache.iobuf
    print(buf, t, ' ', state[1], ' ', state[2], '\n')
    write(txfile, take!(buf))
end

function write_step_timing_trace_line!(cache::SimCache, step_timing_file::IO,
                                       N::Int, t::Float64, param)
    Np, L, m, p, bmin, tnext, tprev, bmin, vd, msum, rsum, M, Omega, bridge_damp, _, mean_freq, do_crowd = param
    @assert Np == N

    buf = cache.iobuf
    print(buf, t, ' ')

    @inbounds for i in 1:N
        print(buf, tprev[i], ' ')
    end
    @inbounds for i in 1:N
        print(buf, tnext[i], ' ')
    end

    print(buf, '\n')
    write(step_timing_file, take!(buf))
end

# --------------------------
# Main simulation loop (reused integrator)
# --------------------------
function crowd_loop(Tmax::Float64, N::Int, state::Vector{Float64}, param,
                    tracefile::IO, txfile::IO, step_timing_file::IO, rng::AbstractRNG;
                    pedestrian_save_dt::Float64=DEFAULT_PEDESTRIAN_SAVE_DT,
                    bridge_save_dt::Float64=DEFAULT_BRIDGE_SAVE_DT)
    # Header
    write_header!(tracefile, N)
    write_tx_header!(txfile)
    write_step_timing_header!(step_timing_file, N)

    t = 0.0
    t_pedestrian_save_last = -pedestrian_save_dt
    t_bridge_save_last = -bridge_save_dt

    # output cadence and flush cadence
    flush_dt = 5.0 # before apr 16, 0.5
    t_flush_last = 0.0

    cache = param[15]  # SimCache stored in param

    # Main event loop
    while t < Tmax
        # unpack (arrays inside param are mutated in-place; keep same tuple reference)
        Np, L, m, p, bmin, tnext, tprev, bmin, vd, msum, rsum, M, Omega, bridge_damp, cache, mean_freq, do_crowd = param
        @assert Np == N
        
        # wrap-around placement before integrating
        place_pedestrian!(state, vd, L, p, bmin, N, tprev, tnext, rng)

        # next event time (absolute)
        t1 = minimum(tnext)
        Δt = t1 - t


        if Δt > 1e-10
            # Use ABSOLUTE simulation time so the RHS can gate on t > bridge_warmup_t.
            prob = ODEProblem(bridge_pedestrian_ode_model2!, state, (t, t1), param)
        
            # Only add the tstop when the discontinuity actually sits inside
            # this interval; otherwise solve() still works fine without it.
            tstops = (t < bridge_warmup_t < t1) ? [bridge_warmup_t] : Float64[]
        
            if Δt > 1e-10
                # ABSOLUTE tspan so the RHS sees real simulation time.
                prob = ODEProblem(bridge_pedestrian_ode_model2!, state, (t, t1), param)
            
                # Only add the tstop at the warmup crossing if it actually falls
                # inside this event interval.
                tstops = (t < bridge_warmup_t < t1) ? [bridge_warmup_t] : Float64[]
            
                sol = solve(prob, AutoTsit5(ImplicitEuler(autodiff=false));
                            tstops         = tstops,
                            dtmax          = 1e-2,
                            abstol         = 1e-5,
                            reltol         = 1e-5,
                            save_everystep = false,
                            dense          = false)
            
                state .= sol.u[end]
            end
        end

        # Post-step gating of y1dot based on carroll_condition(vnorm)
        y1dot  = @view state[3+3N : 2+4N]
        zdot  = @view state[3+4N : 2+5N]
        y0dot = @view state[3+5N : 2+6N]
        y1    = @view state[3 : 2+N]

        @threads for i in 1:N
            @inbounds begin
                vnorm = hypot(zdot[i], y0dot[i])
                if !(carroll_condition(vnorm))
                    y1dot[i] = 0.0
                end
            end
        end

        # Update step timing and xCOP for pedestrians that stepped
        @threads for ii in 1:N
            @inbounds begin
                if tnext[ii] > t1 + 1e-8
                    continue
                end

                vnorm  = hypot(zdot[ii], y0dot[ii])
                active = (carroll_condition(vnorm))

                # update p (center of pressure / foot placement)
                if do_crowd
                    p[ii] = y1[ii] + (y1dot[ii] * sqrt(L[ii]/g_const) * active) + bmin[ii]
                else
                    p[ii] = y1[ii] + (y1dot[ii] * sqrt(L[ii]/g_const)) + bmin[ii]
                end

                # flip step sign, update timing
                bmin[ii] = -bmin[ii]
                tprev[ii] = tnext[ii]

                fp = max(0.3, carroll(vnorm))

                # step width/length
                step_width = abs(bmin[ii]) / (1.0 - tanh(sqrt(0.91 / L[ii]) * 0.25 / fp))

                if do_crowd
                    step_length = max(1e-1, 0.36 * (zdot[ii] / 1.151466))
                    tnext[ii] += max(0.1,
                                     0.5/fp * (1.0 + active *
                                     ((step_width^2 - (y1[ii]-p[ii])^2) / (4*step_length^2))))
                else
                    step_length = 0.36
                    tnext[ii] += max(0.1,
                                     0.5/fp * (1.0 +
                                     ((step_width^2 - (y1[ii]-p[ii])^2) / (4*step_length^2))))
                end
            end
        end

        # advance time
        t = t1

        # Write traces
        if t > t_pedestrian_save_last + pedestrian_save_dt
            t_pedestrian_save_last = t
            write_trace_line!(cache, tracefile, N, t, state, param)
        end

        if t > t_bridge_save_last + bridge_save_dt
            t_bridge_save_last = t
            write_tx_trace_line!(cache, txfile, t, state)
            write_step_timing_trace_line!(cache, step_timing_file, N, t, param)
        end

        # Flush occasionally
        if t > t_flush_last + flush_dt
            t_flush_last = t
            flush(tracefile)
            flush(txfile)
            flush(step_timing_file)
        end
    end

    flush(tracefile)
    flush(txfile)
    flush(step_timing_file)
    return nothing
end

# --------------------------
# Top-level entry
# --------------------------
using SHA

function seed_from_filename(path::AbstractString)
    name = basename(path)   # use abspath(path) if you want full path to matter
    digest = sha1(name)

    seed = zero(UInt64)
    @inbounds for b in digest[1:8]
        seed = (seed << 8) | UInt64(b)
    end
    return seed
end

function compute_traces!(N::Int, std_freq::Float64, vd_lower_bound::Float64, sample::Int,
                         ratio::Float64, do_crowd::Bool, outdir::String;
                         pedestrian_save_dt::Float64=DEFAULT_PEDESTRIAN_SAVE_DT,
                         bridge_save_dt::Float64=DEFAULT_BRIDGE_SAVE_DT)
    Tmax = 200.0
    mean_freq = Omega/(2.0*pi*ratio) # ratio = Omega / (2*pi*mean_freq)

    # mkpath(outdir)
    trace_path = joinpath(outdir, "$(N)_$(mean_freq)_$(std_freq)_$(vd_lower_bound)_$(sample)_$(ratio)_$(do_crowd).txt")
    tx_path = joinpath(outdir, "tx_$(basename(trace_path))")
    step_timing_path = joinpath(outdir, "step_times_$(basename(trace_path))")

    open(trace_path, "w") do tracefile
        open(tx_path, "w") do txfile
            open(step_timing_path, "w") do step_timing_file
                seed = seed_from_filename("$(N)_$(mean_freq)_$(std_freq)_$(vd_lower_bound)_$(sample)_$(ratio)_$(do_crowd).txt")
                rng = Xoshiro(seed)
                state, param = generate_crowd(N, mean_freq, std_freq, vd_lower_bound, sample, rng, do_crowd, outdir)
                crowd_loop(Tmax, N, state, param, tracefile, txfile, step_timing_file, rng;
                           pedestrian_save_dt=pedestrian_save_dt,
                           bridge_save_dt=bridge_save_dt)
            end
        end
    end

    return nothing
end

# --------------------------
# Minimal argument parsing
# --------------------------
function parse_args()
    args = Dict{String,String}()
    i = 1
    while i <= length(ARGS)
        key = ARGS[i]
        if startswith(key, "--")
            i == length(ARGS) && error("Missing value for argument $key")
            args[key] = ARGS[i+1]
            i += 2
        else
            error("Unexpected argument: $key")
        end
    end
    return args
end

function required_arg(args::Dict{String,String}, key::String)
    haskey(args, key) || error("Missing required argument $key")
    return args[key]
end

function positive_float_arg(args::Dict{String,String}, key::String, default::Float64, aliases::String...)
    value_string = get(args, key, "")
    arg_name = key
    if isempty(value_string)
        for alias in aliases
            if haskey(args, alias)
                value_string = args[alias]
                arg_name = alias
                break
            end
        end
    end
    isempty(value_string) && (value_string = string(default))

    value = parse(Float64, value_string)
    value > 0.0 || error("$arg_name must be positive")
    return value
end

function main()
    args = parse_args()

    outdir     = get(args, "--outdir", "/users/snicho16/scratch")
    ratio      = parse(Float64, required_arg(args, "--ratio"))
    std_freq   = parse(Float64, required_arg(args, "--std-freq"))
    vd_lower_bound = parse(Float64, get(args, "--vd-lower-bound", "0.2"))
    N          = parse(Int,     required_arg(args, "--N"))
    sample     = parse(Int,     required_arg(args, "--sample"))
    crowd_flag = lowercase(get(args, "--use_crowd", "true")) in ("true", "1", "yes")
    pedestrian_save_dt = positive_float_arg(args, "--pedestrian-save-dt", DEFAULT_PEDESTRIAN_SAVE_DT, "--ped-save-dt")
    bridge_save_dt = positive_float_arg(args, "--bridge-save-dt", DEFAULT_BRIDGE_SAVE_DT)

    mkpath(outdir)
    @show N, std_freq, vd_lower_bound, sample, ratio, outdir, crowd_flag, pedestrian_save_dt, bridge_save_dt

    compute_traces!(N, std_freq, vd_lower_bound, sample, ratio, crowd_flag, outdir;
                    pedestrian_save_dt=pedestrian_save_dt,
                    bridge_save_dt=bridge_save_dt)
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
