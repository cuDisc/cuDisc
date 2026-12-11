#include <cfloat>
#include <iostream>
#include <limits>
#include <stdexcept>
#include "cuda_runtime.h"

#include "grid.h"
#include "dustdynamics.h"
#include "dustdynamics1D.h"
#include "icevapour.h"
#include "constants.h"
#include "reductions.h"
#include "van_leer.h"
#include "drag_const.h"

// 1D (radial) dust advection-diffusion. The fields have a single row,
// j = g.Nghost, except where noted.


/* Launch configuration for the 1D dust kernels.
 *
 * The grain-size index k is contiguous in memory, so the kernels map it to
 * threadIdx.x, with the radial index on z (as for the 2D kernels, with no
 * vertical index). The block shape adapts to the number of species.
 */
struct DustLaunch {
    dim3 blocks, threads ;
} ;
static DustLaunch dust_launch(const Grid& g, int Nd) {
    int tx = 1 ;
    while (tx < Nd && tx < 32) tx *= 2 ;
    int tz = 256/tx < 64 ? 256/tx : 64 ;
    dim3 threads(tx, 1, tz) ;
    return {dim3((Nd + tx - 1)/tx, 1, (g.NR + 2*g.Nghost + tz - 1)/tz), threads} ;
}

// Start and stride of the grid-stride loops over i (on z) and k (on x)
struct Stride {
    int i, k, di, dk ;
} ;
__device__ inline Stride stride1D() {
    return {int(threadIdx.z + blockIdx.z*blockDim.z), int(threadIdx.x + blockIdx.x*blockDim.x),
            int(gridDim.z*blockDim.z), int(gridDim.x*blockDim.x)} ;
}

/* Entry k of a field with n entries per cell, for fields shared by all the
 * species of a tracer: the dust's D is used for the ice of every species
 * (k = s*Nd + bin), and D_vap(i,j,0) for every vapour (n = 1).
 */
__host__ __device__ inline int wrap(int k, int n) {
    return k < n ? k : k % n ;
}

template<bool full_stokes>
__global__
void _calc_dust_vel(GridRef g, Field3DRef<Prims1D> W_d, FieldRef<Prims1D> W_g, FieldConstRef<double> cs, double GMstar, Field3DRef<Grain> grain_props, Field3DRef<double> D, double mu) {

    Stride t = stride1D() ;

    int j = g.Nghost;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost; i+=t.di) {
        for (int k=t.k; k<W_d.Nd; k+=t.dk) {

            double Om = sqrt(GMstar/g.Rc(i))/g.Rc(i);
            double St = calc_t_s<full_stokes>(W_d(i,j,k), W_g(i,j), grain_props(i,j,k).a, grain_props(i,j,k).rho, cs(i,j), mu, Om) * Om;

            double _alpha = D(i,j,k) * Om / (cs(i,j)*cs(i,j) * W_g(i,j).Sig);

            W_d(i,j,k).v_R = (W_g(i,j).v_R + 2.*(W_g(i,j).v_phi-Om*g.Rc(i))*St)/(1.+St*St);
            W_d(i,j,k).v_phi = Om*g.Rc(i) + 0.5*(-W_g(i,j).v_R*St + 2.*(W_g(i,j).v_phi-Om*g.Rc(i)))/(1.+St*St);
            W_d(i,j,k).v_Z = St * cs(i,j) * sqrt(1./(1.+St/_alpha));
        }
    }

}

// As above, with the dust-gas relative velocity averaged over the vertical
// structure of the 2D gas
template<bool full_stokes>
__global__
void _calc_dust_vel(GridRef g, GridRef g2D, Field3DRef<Prims1D> W_d, FieldRef<Prims1D> W_g, FieldRef<Prims> W_g2D, FieldConstRef<double> cs, double GMstar, RealType rho_m, Field3DRef<Grain> grain_props, Field3DRef<double> D, double mu) {

    Stride t = stride1D() ;

    int j = g.Nghost;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost; i+=t.di) {
        for (int k=t.k; k<W_d.Nd; k+=t.dk) {

            double Om = sqrt(GMstar/g.Rc(i))/g.Rc(i);
            double St = calc_t_s<full_stokes>(W_d(i,j,k), W_g(i,j), grain_props(i,j,k).a, rho_m, cs(i,j), mu, Om) * Om;

            double _alpha = D(i,j,k) * Om / (cs(i,j)*cs(i,j) * W_g(i,j).Sig);

            double A = 2.*(cs(i,j)*cs(i,j)/(Om*Om)) * _alpha / St;
            double I=0;
            for (int l=g.Nghost; l<g2D.Nphi+g.Nghost; l++) {
                I += W_g2D(i,l).rho*W_g2D(i,l).v_R*exp(-g2D.Zc(i,l)*g2D.Zc(i,l) / A) * g2D.dZe(i,l);
            }

            double vdgbar = sqrt(1.+St/_alpha)/W_g(i,j).Sig * 2. * I;

            W_d(i,j,k).v_R = (vdgbar + 2.*(W_g(i,j).v_phi-Om*g.Rc(i))*St)/(1.+St*St);
            W_d(i,j,k).v_phi = Om*g.Rc(i) + 0.5*(-vdgbar*St + 2.*(W_g(i,j).v_phi-Om*g.Rc(i)))/(1.+St*St);
            W_d(i,j,k).v_Z = St * cs(i,j) * sqrt(1./(1.+St/_alpha));
        }
    }

}

template<bool full_stokes>
void calculate_dust_vel(Grid& g, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g,
                        FieldConstRef<double>& cs, Star& star, SizeGrid& sizes, Field3DRef<double>& D, double mu) {

    DustLaunch L = dust_launch(g, W_d.Nd) ;
    _calc_dust_vel<full_stokes><<<L.blocks,L.threads>>>(g, W_d, W_g, cs, star.GM, sizes.grain_props, D, mu);
    check_CUDA_errors("_calc_dust_vel");
}

template<bool full_stokes>
void calculate_dust_vel(Grid& g, Grid& g2D, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, Field<Prims>& W_g2D,
                        FieldConstRef<double>& cs, Star& star, SizeGrid& sizes, Field3DRef<double>& D, double mu) {

    DustLaunch L = dust_launch(g, W_d.Nd) ;
    _calc_dust_vel<full_stokes><<<L.blocks,L.threads>>>(g, g2D, W_d, W_g, W_g2D, cs, star.GM, sizes.solid_density(), sizes.grain_props, D, mu);
    check_CUDA_errors("_calc_dust_vel");
}

__device__
double vl(GridRef& g, Field3DConstRef<Prims1D>& Qty, int i, int k, int qidx) {
    return vl_R(g, Qty, i, g.Nghost, k, qidx) ;
}

// Diffusive flux through the inner face of cell i, down the gradient of the
// dust-to-gas ratio. D is indexed by entry wrap(k, D.Nd).
__device__
double compute_diff_flux(GridRef& g, Field3DConstRef<Prims1D>& W_d, FieldConstRef<Prims1D>& W_g, Field3DConstRef<double>& D, int i, int k, double gas_floor, int bound) {

    if ((i < g.Nghost+1 && !(bound & BoundaryFlags::set_ext_R_inner)) || (i > g.NR+g.Nghost-1 && !(bound & BoundaryFlags::set_ext_R_outer))) { return 0.; }
    else if (W_g(i,g.Nghost).Sig < 1.1*gas_floor) {
        return 0 ;
    }

    int kD = wrap(k, D.Nd) ;

    double dRc = g.dRc(i-1);
    double dRe = g.Re(i)-g.Rc(i-1);

    double D_e = D(i-1,g.Nghost,kD) + dRe*(D(i,g.Nghost,kD)-D(i-1,g.Nghost,kD)) / dRc;
    double ddtg = (W_d(i,g.Nghost,k).Sig/W_g(i,g.Nghost).Sig - W_d(i-1,g.Nghost,k).Sig/W_g(i-1,g.Nghost).Sig) / dRc;

    double flux = - D_e * ddtg;

    return flux;
}

/* Mass flux through the inner face of cell i, from the cell values (donor
 * cell) or the Van Leer reconstruction: no advective flux where the flow
 * diverges from the face, else upwind of the Roe-averaged velocity v_av.
 * Sets flux unless v_av is NaN.
 *
 * The donor-cell and Van Leer versions are kept separate (as written)
 * because merging them changes the FMA contraction, and so the results at
 * round-off level.
 */
__device__
void construct_diff_fluxes(GridRef& g, double v_l, double v_r, double v_av, 
                  double sig_l, double sig_r, Field3DRef<double>& flux, double diff_flux, int i, int k) {

    if (v_l < 0 && v_r > 0) {
        flux(i,g.Nghost,k) = diff_flux; 
    }
    
    else if (v_av > 0.) {  
        flux(i,g.Nghost,k) = sig_l*v_l + diff_flux;
    }

    else if (v_av < 0.) {   
        flux(i,g.Nghost,k) = sig_r*v_r + diff_flux;
    }

    else if (v_av == 0.) {
        flux(i,g.Nghost,k) = 0.5*(sig_l*v_l + sig_r*v_r + 2*diff_flux);
    }
}

__device__
void dust_diff_flux(GridRef& g, Field3DConstRef<Prims1D>& W_d, int i, int k, Field3DRef<double>& flux, double diff_flux) {

    int j = g.Nghost;

    double sig_l = W_d(i-1,j,k).Sig;
    double sig_r = W_d(i,j,k).Sig;

    double v_l = W_d(i-1,j,k).v_R;
    double v_r = W_d(i,j,k).v_R;
    double rhorat, v_av;

    rhorat = std::pow(sig_r, 0.5)/std::pow(sig_l, 0.5);
    v_av = (v_l + rhorat * v_r) / (1. + rhorat);

    // Construct fluxes depending on sign of interface velocities

    construct_diff_fluxes(g, v_l, v_r, v_av, sig_l, sig_r, flux, diff_flux, i, k);
}

__device__
void dust_diff_flux_vl(GridRef& g, Field3DConstRef<Prims1D>& W_d, int i, int k, Field3DRef<double> flux, double diff_flux) {

    int j = g.Nghost;

    double dR_l = g.Re(i)-g.Rc(i-1);
    double dR_r = g.Re(i)-g.Rc(i);

    double sig_l = W_d(i-1,j,k).Sig + vl(g,W_d,i-1,k,0)*dR_l;
    double sig_r = W_d(i,j,k).Sig + vl(g,W_d,i,k,0)*dR_r;

    double v_l = W_d(i-1,j,k).v_R + vl(g,W_d,i-1,k,1)*dR_l;
    double v_r = W_d(i,j,k).v_R + vl(g,W_d,i,k,1)*dR_r;

    double rhorat, v_av;

    rhorat = std::pow(sig_r, 0.5)/std::pow(sig_l, 0.5);
    v_av = (v_l + rhorat * v_r) / (1. + rhorat);

    // Construct fluxes depending on sign of interface velocities

    construct_diff_fluxes(g, v_l, v_r, v_av, sig_l, sig_r, flux, diff_flux, i, k);
}

template<bool van_leer>
__global__ void _calc_fluxes(GridRef g, Field3DConstRef<Prims1D> W_d, FieldConstRef<Prims1D> W_g,
                             Field3DRef<double> flux, Field3DConstRef<double> D, double gas_floor, int bound) {

    Stride t = stride1D() ;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost+1; i+=t.di) {
        for (int k=t.k; k<W_d.Nd; k+=t.dk) {
            double diff_flux = compute_diff_flux(g, W_d, W_g, D, i, k, gas_floor, bound);
            if constexpr (van_leer)
                dust_diff_flux_vl(g, W_d, i, k, flux, diff_flux);
            else
                dust_diff_flux(g, W_d, i, k, flux, diff_flux);
        }
    }
}

/* _set_bounds_d
 *
 * Fill the radial ghost cells. Open boundaries copy the last active cell
 * where it flows out and reflect (inner) or reverse v_R (outer) where it
 * flows in.
 */
__global__
void _set_bounds_d(GridRef g, Field3DRef<Prims1D> W_d, int bound) {

    Stride t = stride1D() ;

    int j = g.Nghost;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int k=t.k; k<W_d.Nd; k+=t.dk) {

            if (i < g.Nghost) {
                int ib = g.Nghost ;
                if ((bound & BoundaryFlags::open_R_inner) && W_d(ib,j,k).v_R < 0.) {
                    W_d(i,j,k) = W_d(ib,j,k) ;
                }
                else if ((bound & BoundaryFlags::open_R_inner) || !(bound & BoundaryFlags::set_ext_R_inner)) {
                    W_d(i,j,k) = W_d(2*ib-1-i,j,k) ;
                    W_d(i,j,k).v_R *= -1 ;
                }
            }

            if (i>=g.NR+g.Nghost) {
                if (!(bound & BoundaryFlags::set_ext_R_outer) || (bound & BoundaryFlags::open_R_outer)) {
                    W_d(i,j,k) = W_d(g.NR+g.Nghost-1,j,k) ;
                    if (!((bound & BoundaryFlags::open_R_outer) && W_d(i,j,k).v_R > 0.))
                        W_d(i,j,k).v_R *= -1 ;
                }
            }
        }
    }
}

/* Mask the flux through a boundary face: none passes a reflecting boundary
 * and only outflow an open one, while an externally set boundary is left
 * alone. Inflow is flux*inflow_sign > 0.
 */
__device__ inline
void mask_boundary_flux(double& flux, int bound, int open_flag, int ext_flag, double inflow_sign) {
    if (bound & open_flag) {
        if (inflow_sign*flux > 0)
            flux = 0.;
    }
    else if (!(bound & ext_flag)) {
        flux = 0.;
    }
}

__global__ void _set_boundary_flux(GridRef g, int bound, Field3DRef<double> flux) {

    Stride t = stride1D() ;

    int j = g.Nghost;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int k=t.k; k<flux.Nd; k+=t.dk) {
            if (i <= g.Nghost)
                mask_boundary_flux(flux(i,j,k), bound, BoundaryFlags::open_R_inner, BoundaryFlags::set_ext_R_inner, 1.) ;
            if (i >= g.NR+g.Nghost)
                mask_boundary_flux(flux(i,j,k), bound, BoundaryFlags::open_R_outer, BoundaryFlags::set_ext_R_outer, -1.) ;
        }
    }
}

/* Update Sig by dt: W_out = W_in + fluxes, floored at floor*Sig_gas. W_out
 * may be W_in.
 */
__global__ void _update_Sig(GridRef g, Field3DRef<Prims1D> W_out, Field3DRef<Prims1D> W_in, FieldConstRef<Prims1D> W_g, double dt, Field3DRef<double> flux, double floor) {

    Stride t = stride1D() ;

    int j = g.Nghost;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost; i+=t.di) {
        for (int k=t.k; k<W_in.Nd; k+=t.dk) {

            double dRf = g.Re(i) * flux(i,j,k) - g.Re(i+1) * flux(i+1,j,k);
            double dV = 0.5 * (g.Re(i+1)*g.Re(i+1) - g.Re(i)*g.Re(i));

            W_out(i,j,k).Sig = W_in(i,j,k).Sig + (dt/dV)*dRf;

            if (W_out(i,j,k).Sig < 1.1*floor*W_g(i,g.Nghost).Sig) { W_out(i,j,k).Sig = floor*W_g(i,g.Nghost).Sig; }
        }
    }
}

// Copy the externally set ghost cells of W_d to W_d_mid
__global__ void copy_boundaries(GridRef g, Field3DRef<Prims1D> W_d, Field3DRef<Prims1D> W_d_mid, int bound) {

    Stride t = stride1D() ;

    int j = g.Nghost;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int k=t.k; k<W_d.Nd; k+=t.dk) {
            if (i < g.Nghost && (bound & BoundaryFlags::set_ext_R_inner))
                W_d_mid(i,j,k) = W_d(i,j,k);
            if (i >= g.NR+g.Nghost && (bound & BoundaryFlags::set_ext_R_outer))
                W_d_mid(i,j,k) = W_d(i,j,k);
        }
    }
}

template<bool use_full_stokes>
void DustDyn1D<use_full_stokes>::compute_fluxes(Grid& g, Field3DRef<Prims1D> W, const Field<Prims1D>& W_g,
                                                Field3DRef<double> flux, Field3DConstRef<double> D, bool van_leer) {

    DustLaunch L = dust_launch(g, W.Nd) ;

    _set_bounds_d<<<L.blocks,L.threads>>>(g, W, _boundary);
    check_CUDA_errors("_set_bounds_d");

    if (van_leer)
        _calc_fluxes<true><<<L.blocks,L.threads>>>(g, W, W_g, flux, D, _gas_floor, _boundary);
    else
        _calc_fluxes<false><<<L.blocks,L.threads>>>(g, W, W_g, flux, D, _gas_floor, _boundary);
    check_CUDA_errors("_calc_fluxes");

    _set_boundary_flux<<<L.blocks,L.threads>>>(g, _boundary, flux);
    check_CUDA_errors("_set_boundary_flux");
}

static void update_Sig(Grid& g, Field3DRef<Prims1D> W_out, Field3DRef<Prims1D> W_in, const Field<Prims1D>& W_g,
                       double dt, Field3DRef<double> flux, double floor) {
    DustLaunch L = dust_launch(g, W_in.Nd) ;
    _update_Sig<<<L.blocks,L.threads>>>(g, W_out, W_in, W_g, dt, flux, floor);
    check_CUDA_errors("_update_Sig");
}

static void copy_ext_boundaries(Grid& g, Field3DRef<Prims1D> W, Field3DRef<Prims1D> W_mid, int bound) {
    if (bound & BoundaryFlags::set_ext_R_inner || bound & BoundaryFlags::set_ext_R_outer) {
        DustLaunch L = dust_launch(g, W.Nd) ;
        copy_boundaries<<<L.blocks,L.threads>>>(g, W, W_mid, bound);
        check_CUDA_errors("copy_boundaries");
    }
}

/* One step of the dust without tracers: donor-cell fluxes and a half step,
 * the velocities at the half step, then Van Leer fluxes and the full step.
 * update_vel(W) sets the dust velocities of W.
 */
template<bool use_full_stokes>
template<class VelUpdate>
void DustDyn1D<use_full_stokes>::dust_step(Grid& g, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, double dt, VelUpdate update_vel) {

    if (_boundary & BoundaryFlags::const_Mdot_R_inner || _boundary & BoundaryFlags::const_Mdot_R_outer) {
        throw std::runtime_error("Const Mdot BC not implemented for 1D dust, please change") ;
    }

    Field3D<Prims1D> W_d_mid = create_field3D<Prims1D>(g, W_d.Nd);
    Field3D<double> flux = create_field3D<double>(g, W_d.Nd);

    copy_ext_boundaries(g, W_d, W_d_mid, _boundary);

    // Donor-cell fluxes, and update a half time step
    compute_fluxes(g, W_d, W_g, flux, _D, false);
    update_Sig(g, W_d_mid, W_d, W_g, 0.5*dt, flux, _floor);
    (void) cudaDeviceSynchronize();
    update_vel(W_d_mid);

    // Van Leer fluxes, and update a full time step
    compute_fluxes(g, W_d_mid, W_g, flux, _D, true);
    update_Sig(g, W_d, W_d, W_g, dt, flux, _floor);
    (void) cudaDeviceSynchronize();
    update_vel(W_d);
}

template<bool use_full_stokes>
void DustDyn1D<use_full_stokes>::operator() (Grid& g, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, double dt) {
    dust_step(g, W_d, W_g, dt, [&](Field3D<Prims1D>& W) {
        calculate_dust_vel<use_full_stokes>(g, W, W_g, _cs, _star, _sizes, _D, _mu);
    }) ;
}

template<bool use_full_stokes>
void DustDyn1D<use_full_stokes>::operator() (Grid& g, Grid& g2D, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, Field<Prims>& W_g2D, double dt) {
    dust_step(g, W_d, W_g, dt, [&](Field3D<Prims1D>& W) {
        calculate_dust_vel<use_full_stokes>(g, g2D, W, W_g, W_g2D, _cs, _star, _sizes, _D, _mu);
    }) ;
}

// Ice-vapour dynamics. The ice of each species is a tracer of the dust (a
// Field4D with the dust's size bins for each species), transported for all
// species at once on the flat() view (entry s*Nd + k), which uses the dust's
// D for bin k (see wrap). The vapours diffuse with the gas, all species at
// once with D_vap(i,j,0).
//
// These kernels cover all rows j of the field.

__global__ void _init_tracer_prims(GridRef g, Field3DRef<Prims1D> w, FieldConstRef<Prims1D> wg, Field4DRef<Prims1D> w_trac, Field3DRef<Prims1D> w_trac_vap, Field3DRef<Prims1D> w_trac_vap_mid, MoleculesRef mol) {

    Stride t = stride1D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=0; j<g.Nphi+2*g.Nghost; j++) {

            // The vapours, once per cell
            if (t.k == 0) {
                for (int s=0; s<mol.Ns; s++) {
                    w_trac_vap(i,j,s)[0] = mol.vap(i,j,s);
                    w_trac_vap_mid(i,j,s)[0] = mol.vap(i,j,s);

                    for (int l=1; l<4; l++) {
                        w_trac_vap(i,j,s)[l] = wg(i,j)[l];
                        w_trac_vap_mid(i,j,s)[l] = wg(i,j)[l];
                    }
                }
            }

            for (int k=t.k; k<w.Nd; k+=t.dk) {
                for (int s=0; s<mol.Ns; s++) {
                    w_trac(i,j,s,k)[0] = mol.ice(i,j,s,k);
                    for (int l=1; l<4; l++) {
                        w_trac(i,j,s,k)[l] = w(i,j,k)[l];
                    }
                }
            }
        }
    }

}

// Copy w_trac to tracers, flooring at floor*Sig_gas
__global__ void _update_tracers(GridRef g, Field3DRef<Prims1D> w_trac, FieldConstRef<Prims1D> w_gas, Field3DRef<double> tracers, double floor, bool ghosts) {

    Stride t = stride1D() ;

    int i0 = ghosts ? 0 : g.Nghost ;

    for (int i=t.i+i0; i<g.NR+2*g.Nghost-i0; i+=t.di) {
        for (int j=i0; j<g.Nphi+2*g.Nghost-i0; j++) {
            for (int k=t.k; k<w_trac.Nd; k+=t.dk) {

                double f = w_trac(i,j,k)[0] / (floor * w_gas(i,j)[0]) ;
                if (f < 1.1) {
                    tracers(i,j,k) = w_gas(i,j)[0] * floor;
                }
                else{
                    tracers(i,j,k) = w_trac(i,j,k)[0];
                }

            }
        }
    }

}

__global__ void _copy_dust_vels(GridRef g, Field3DRef<Prims1D> wd, Field4DRef<Prims1D> wtrac) {

    Stride t = stride1D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=0; j<g.Nphi+2*g.Nghost; j++) {
            for (int k=t.k; k<wd.Nd; k+=t.dk) {
                for (int s=0; s<wtrac.Ns; s++) {
                    for (int l=1; l<4; l++) {
                        wtrac(i,j,s,k)[l] = wd(i,j,k)[l];
                    }
                }
            }
        }
    }
}

template<bool use_full_stokes>
void DustDyn1D<use_full_stokes>::operator() (Grid& g, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, Molecules& mol, Field3D<double>& D_vap, double dt, SizeGrid& sizes) {

    if (_boundary & BoundaryFlags::const_Mdot_R_inner || _boundary & BoundaryFlags::const_Mdot_R_outer) {
        throw std::runtime_error("Const Mdot BC not implemented for 1D dust, please change") ;
    } 
    if (mol.num_dust() != W_d.Nd)
        throw std::invalid_argument("DustDyn1D: the molecules must have the number of grain sizes of the dust") ;

    int Nd = W_d.Nd, Ns = mol.num_species() ;
    double trac_floor = 1e-100*_floor ;

    Field3D<Prims1D> W_d_mid = create_field3D<Prims1D>(g, Nd);
    Field4D<Prims1D> W_trac_mid = create_field4D<Prims1D>(g, Ns, Nd);

    Field4D<Prims1D> W_trac = create_field4D<Prims1D>(g, Ns, Nd);
    Field3D<Prims1D> W_trac_vap = create_field3D<Prims1D>(g, Ns);
    Field3D<Prims1D> W_trac_vap_mid = create_field3D<Prims1D>(g, Ns);

    DustLaunch L = dust_launch(g, Nd) ;
    _init_tracer_prims<<<L.blocks,L.threads>>>(g, W_d, W_g, W_trac, W_trac_vap, W_trac_vap_mid, mol);
    check_CUDA_errors("_init_tracer_prims");

    copy_ext_boundaries(g, W_d, W_d_mid, _boundary);
    copy_ext_boundaries(g, W_trac.flat(), W_trac_mid.flat(), _boundary);

    Field3D<double> flux = create_field3D<double>(g, Nd);
    Field4D<double> flux_trac = create_field4D<double>(g, Ns, Nd);
    Field3D<double> flux_vap = create_field3D<double>(g, Ns);

    // The dust's D with exactly Nd entries, so that ice entry s*Nd + k
    // wraps to bin k, and D_vap(i,j,0) for every vapour
    Field3DConstRef<double> D_ice(Field3DConstRef<double>(_D), 0, Nd) ;
    Field3DConstRef<double> D_v(Field3DConstRef<double>(D_vap), 0, 1) ;

    // Donor-cell fluxes, and update a half time step

    compute_fluxes(g, W_d, W_g, flux, _D, false);
    compute_fluxes(g, W_trac.flat(), W_g, flux_trac.flat(), D_ice, false);

    update_Sig(g, W_d_mid, W_d, W_g, 0.5*dt, flux, _floor);
    update_Sig(g, W_trac_mid.flat(), W_trac.flat(), W_g, 0.5*dt, flux_trac.flat(), trac_floor);
    (void) cudaDeviceSynchronize();

    sizes.update_sizes(W_g, W_d_mid, W_trac_mid);
    calculate_dust_vel<use_full_stokes>(g, W_d_mid, W_g, _cs, _star, sizes, _D, _mu);

    _copy_dust_vels<<<L.blocks,L.threads>>>(g, W_d_mid, W_trac_mid);
    check_CUDA_errors("_copy_dust_vels");

    // Van Leer fluxes, and update a full time step

    compute_fluxes(g, W_d_mid, W_g, flux, _D, true);
    compute_fluxes(g, W_trac_mid.flat(), W_g, flux_trac.flat(), D_ice, true);

    update_Sig(g, W_d, W_d, W_g, dt, flux, _floor);
    update_Sig(g, W_trac.flat(), W_trac.flat(), W_g, dt, flux_trac.flat(), trac_floor);
    (void) cudaDeviceSynchronize();

    sizes.update_sizes(W_g, W_d, W_trac);
    calculate_dust_vel<use_full_stokes>(g, W_d, W_g, _cs, _star, sizes, _D, _mu);

    DustLaunch L_trac = dust_launch(g, Ns*Nd) ;
    _update_tracers<<<L_trac.blocks,L_trac.threads>>>(g, W_trac.flat(), W_g, mol.ice.flat(), trac_floor, false);
    check_CUDA_errors("_update_tracers");

    // Vapour update, all species at once

    copy_ext_boundaries(g, W_trac_vap, W_trac_vap_mid, _boundary);

    compute_fluxes(g, W_trac_vap, W_g, flux_vap, D_v, false);
    update_Sig(g, W_trac_vap_mid, W_trac_vap, W_g, 0.5*dt, flux_vap, trac_floor);

    compute_fluxes(g, W_trac_vap_mid, W_g, flux_vap, D_v, true);
    update_Sig(g, W_trac_vap, W_trac_vap, W_g, dt, flux_vap, trac_floor);

    DustLaunch L_vap = dust_launch(g, Ns) ;
    _update_tracers<<<L_vap.blocks,L_vap.threads>>>(g, W_trac_vap, W_g, mol.vap, trac_floor, true);
    check_CUDA_errors("_update_tracers");
}

// Time step limit of advection with v_R and diffusion with D over cell i
__device__ inline
double cell_CFL(GridRef& g, int i, double v_R, double Sig_g, double D,
                double CFL_adv, double CFL_diff, double CFL_k) {

    double dtR = fabs(g.dRe(i)/v_R);
    CFL_k = min(CFL_k, CFL_adv*dtR);

    if (D != 0) {
        dtR = abs(g.dRe(i)*g.dRe(i) * Sig_g / D);
        CFL_k = min(CFL_k, CFL_diff*dtR);
    }
    return CFL_k ;
}

/* Time step limit of each cell, from the dust sizes above 10 times the floor
 * and, if any vapour species is above 10 times its floor (vap may have no
 * entries), the vapour moving with the gas and diffusing with D_vap(i,j,0).
 */
__global__
void _compute_CFL(GridRef g, Field3DConstRef<Prims1D> W_d, FieldConstRef<Prims1D> W_g, FieldRef<double> CFL_grid,
                  Field3DConstRef<double> D, Field3DConstRef<double> vap, Field3DConstRef<double> D_vap,
                  double CFL_adv, double CFL_diff, double floor, double vap_floor) {

    int j = g.Nghost;

    for (int i=threadIdx.x + blockIdx.x*blockDim.x + g.Nghost; i<g.NR+g.Nghost; i+=gridDim.x*blockDim.x) {
        double CFL_k = DBL_MAX;

        bool vap_active = false;
        for (int s=0; s<vap.Nd; s++)
            vap_active = vap_active || !(vap(i,j,s) < 10.*W_g(i,j).Sig*vap_floor);

        if (vap_active)
            CFL_k = cell_CFL(g, i, W_g(i,j).v_R, W_g(i,j).Sig, D_vap(i,j,0), CFL_adv, CFL_diff, CFL_k) ;

        for (int k=0; k<W_d.Nd; k++) {
            if (W_d(i,j,k).Sig < 10.*W_g(i,j).Sig*floor) { continue; }
            CFL_k = cell_CFL(g, i, W_d(i,j,k).v_R, W_g(i,j).Sig, D(i,j,k), CFL_adv, CFL_diff, CFL_k) ;
        }
        CFL_grid(i,j) = CFL_k;
    }
}

template<bool use_full_stokes>
double DustDyn1D<use_full_stokes>::CFL_limit(const Grid& g, const Field3D<Prims1D>& W_dust, const Field<Prims1D>& W_gas,
                                             Field3DConstRef<double> vap, Field3DConstRef<double> D_vap) {

    Field<double> CFL_grid = create_field<double>(g);
    set_all(g, CFL_grid, std::numeric_limits<double>::max());

    _compute_CFL<<<(g.NR + 2*g.Nghost + 63)/64, 64>>>(g, W_dust, W_gas, CFL_grid, _D, vap, D_vap,
                                                       _CFL_adv, _CFL_diff, _floor, 1e-100*_floor);
    check_CUDA_errors("_compute_CFL");
    Reduction::scan_R_min(g, CFL_grid);

    return CFL_grid(g.NR+g.Nghost-1, g.Nghost);
}

template<bool use_full_stokes>
double DustDyn1D<use_full_stokes>::get_CFL_limit(const Grid& g, const Field3D<Prims1D>& W_dust, const Field<Prims1D>& W_gas) {
    // No vapour: an empty view
    Field3DConstRef<double> none(Field3DConstRef<double>(_D), 0, 0) ;
    return CFL_limit(g, W_dust, W_gas, none, none) ;
}

template<bool use_full_stokes>
double DustDyn1D<use_full_stokes>::get_CFL_limit(const Grid& g, const Field3D<Prims1D>& W_dust, const Field<Prims1D>& W_gas,
                                                 const Molecules& mol, const Field3D<double>& D_vap) {
    return CFL_limit(g, W_dust, W_gas, mol.vap, D_vap) ;
}

template class DustDyn1D<true>;
template class DustDyn1D<false>;
