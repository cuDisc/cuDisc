#include <iostream>
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <string>

#include "advection.h"
#include "diffusion_device.h"
#include "field.h"
#include "grid.h"
#include "reductions.h"
#include "dustdynamics.h"
#include "scan.h"
#include "constants.h"
#include "utils.h"
#include "sources.h"
#include "van_leer.h"
#include "icevapour.h"

// Advection-Diffusion Solver


/* Launch configuration for the 3D dust kernels.
 *
 * The grain-size index k is contiguous in memory, so the kernels map it to
 * threadIdx.x, with the vertical and radial indices on y and z. The block
 * shape adapts to the number of species (e.g. 1 for a vapour tracer).
 */
static dim3 dust_threads(int Nd) {
    int tx = 1 ;
    while (tx < Nd && tx < 32) tx *= 2 ;
    int ty = 128/tx < 32 ? 128/tx : 32 ;
    return dim3(tx, ty, 256/(tx*ty)) ;
}
static dim3 dust_blocks(const Grid& g, int Nd, dim3 threads) {
    return dim3((Nd + threads.x - 1)/threads.x,
                (g.Nphi + 2*g.Nghost + threads.y - 1)/threads.y,
                (g.NR + 2*g.Nghost + threads.z - 1)/threads.z) ;
}

struct DustLaunch {
    dim3 blocks, threads ;
} ;
static DustLaunch dust_launch(const Grid& g, int Nd) {
    dim3 threads = dust_threads(Nd) ;
    return {dust_blocks(g, Nd, threads), threads} ;
}

/* Start and stride of the grid-stride loops: in the 3D dust kernels i is on
 * z, j on y and k on x (see dust_threads); in the 2D kernels i is on x and j
 * on y.
 */
struct Stride {
    int i, j, k, di, dj, dk ;
} ;
__device__ inline Stride stride3D() {
    return {int(threadIdx.z + blockIdx.z*blockDim.z), int(threadIdx.y + blockIdx.y*blockDim.y),
            int(threadIdx.x + blockIdx.x*blockDim.x),
            int(gridDim.z*blockDim.z), int(gridDim.y*blockDim.y), int(gridDim.x*blockDim.x)} ;
}
__device__ inline Stride stride2D() {
    return {int(threadIdx.x + blockIdx.x*blockDim.x), int(threadIdx.y + blockIdx.y*blockDim.y), 0,
            int(gridDim.x*blockDim.x), int(gridDim.y*blockDim.y), 1} ;
}

/* Entry k of a field with n entries per cell, for fields shared by all the
 * species of a tracer: the dust's D and active cells are used for the ice of
 * every species (k = s*Nd + bin), and D(i,j,0) for every vapour (n = 1).
 */
__host__ __device__ inline int wrap(int k, int n) {
    return k < n ? k : k % n ;
}

// The dust at the floor: at rest relative to the gas' orbital motion
__host__ __device__ inline Prims floored(const Prims& w_gas, double floor) {
    return {floor*w_gas.rho, 0., w_gas.v_phi, 0.} ;
}

/* Mirror image of the cell w across the Z face j_face (v_R and v_Z are
 * reflected about the face).
 */
__device__ inline Prims reflect_Z(GridRef& g, const Prims& w, int j_face) {
    double c = g.cos_th(j_face), s = g.sin_th(j_face) ;
    Prims r ;
    r[0] = w[0] ;
    r[1] = w[1] * (c*c - s*s) + 2.*w[3]*s*c ;
    r[2] = w[2] ;
    r[3] = w[3] * (-c*c + s*s) + 2.*w[1]*s*c ;
    return r ;
}

/* _set_boundaries
 *
 * Fill the ghost cells at the vertical (radial=false) or radial (radial=true)
 * boundaries, including the corners. Launched once for each, vertical first
 * (see set_dust_boundaries): each pass reads only cells the other pass writes,
 * so the corners are set deterministically.
 *
 * Open boundaries copy the last active cell where it flows out and reflect
 * (radial inner, vertical) or reverse v_R (radial outer) where it flows in.
 */
__global__
void _set_boundaries(GridRef g, Field3DRef<Prims> w, int bound, bool radial) {

    Stride t = stride3D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=t.j; j<g.Nphi+2*g.Nghost; j+=t.dj) {
            for (int k=t.k; k<w.Nd; k+=t.dk) {

                if (radial && i < g.Nghost) {
                    int ib = g.Nghost ;
                    if ((bound & BoundaryFlags::open_R_inner) && w(ib,j,k).v_R < 0.) {
                        w(i,j,k) = w(ib,j,k) ;
                    }
                    else if ((bound & BoundaryFlags::open_R_inner) || !(bound & BoundaryFlags::set_ext_R_inner)) {
                        w(i,j,k) = w(2*ib-1-i,j,k) ;
                        w(i,j,k).v_R *= -1 ;
                    }
                }

                if (!radial && j>=g.Nphi+g.Nghost) {
                    int jf = g.Nphi+g.Nghost ;
                    vec n = g.face_normal_Z(i,jf) ;
                    Prims wb = w(i,jf-1,k) ;
                    if ((bound & BoundaryFlags::open_Z_outer) && wb.v_R*n.R + wb.v_Z*n.Z > 0.) {
                        w(i,j,k) = wb ;
                    }
                    else if ((bound & BoundaryFlags::open_Z_outer) || !(bound & BoundaryFlags::set_ext_Z_outer)) {
                        w(i,j,k) = reflect_Z(g, w(i,2*jf-1-j,k), jf) ;
                    }
                }

                if (radial && i>=g.NR+g.Nghost) {
                    if (!(bound & BoundaryFlags::set_ext_R_outer) || (bound & BoundaryFlags::open_R_outer)) {
                        w(i,j,k) = w(g.NR+g.Nghost-1,j,k) ;
                        if (!((bound & BoundaryFlags::open_R_outer) && w(i,j,k).v_R > 0.))
                            w(i,j,k).v_R *= -1 ;
                    }
                }

                if (!radial && j < g.Nghost) {
                    int jf = g.Nghost ;
                    vec n = g.face_normal_Z(i,jf) ;
                    Prims wb = w(i,jf,k) ;
                    if ((bound & BoundaryFlags::open_Z_inner) && wb.v_R*n.R + wb.v_Z*n.Z < 0.) {
                        w(i,j,k) = wb ;
                    }
                    else if ((bound & BoundaryFlags::open_Z_inner) || !(bound & BoundaryFlags::set_ext_Z_inner)) {
                        w(i,j,k) = reflect_Z(g, w(i,2*jf-1-j,k), jf) ;
                    }
                }
            }
        }
    }
}

void set_dust_boundaries(GridRef g, Field3DRef<Prims> w, int bound, dim3 blocks, dim3 threads) {
    _set_boundaries<<<blocks,threads>>>(g, w, bound, false) ;
    _set_boundaries<<<blocks,threads>>>(g, w, bound, true) ;
    check_CUDA_errors("_set_boundaries") ;
}


__global__
void _calc_conserved(GridRef g, Field3DRef<Quants> q, Field3DRef<Prims> w) {

    Stride t = stride3D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=t.j; j<g.Nphi+2*g.Nghost; j+=t.dj) {
            for (int k=t.k; k<q.Nd; k+=t.dk) {
                q(i,j,k).rho = w(i,j,k).rho;
                q(i,j,k).mom_R = w(i,j,k).v_R * w(i,j,k).rho;
                q(i,j,k).amom_phi = w(i,j,k).v_phi * w(i,j,k).rho * g.Rc(i);
                q(i,j,k).mom_Z = w(i,j,k).v_Z * w(i,j,k).rho;
            }
        }
    }
}

__global__
void _calc_prim(GridRef g, Field3DRef<Quants> q, Field3DRef<Prims> w) {

    Stride t = stride3D() ;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost; i+=t.di) {
        for (int j=t.j+g.Nghost; j<g.Nphi+g.Nghost; j+=t.dj) {
            for (int k=t.k; k<q.Nd; k+=t.dk) {
                w(i,j,k).rho = q(i,j,k).rho;
                w(i,j,k).v_R = q(i,j,k).mom_R/q(i,j,k).rho;
                w(i,j,k).v_phi = q(i,j,k).amom_phi/(q(i,j,k).rho * g.Rc(i));
                w(i,j,k).v_Z = q(i,j,k).mom_Z/q(i,j,k).rho;
            }
        }
    }
}


template<typename T>
__global__
void _fix_negative_density(GridRef g, Field3DRef<T> w, FieldConstRef<Prims> w_gas,
                           double floor) {

    Stride t = stride3D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=t.j; j<g.Nphi+2*g.Nghost; j+=t.dj) {
            for (int k=t.k; k<w.Nd; k+=t.dk) {
                // Protect negative densities only.
                if (!(w(i,j,k)[0] > 0.)) {
                    w(i,j,k)[0]   = w_gas(i,j)[0] * floor;
                    w(i,j,k)[1]  = 0 ;
                    if constexpr (std::is_same_v<T, Prims>)
                        w(i,j,k)[2]  = w_gas(i,j)[2];
                    if constexpr (std::is_same_v<T, Quants>)
                        w(i,j,k)[2]  = w(i,j,k)[0] * w_gas(i,j)[2] * g.Rc(i);
                    w(i,j,k)[3]  = 0 ;
                }
            }
        }
    }
}

/* Diffusive mass fluxes through the R and Z faces of cell (i,j), down the
 * gradient of the dust-to-gas ratio. D is indexed by entry wrap(k, D.Nd).
 */
__device__
double compute_diff_fluxR(GridRef& g, Field3DConstRef<double>& D, Field3DConstRef<Prims>& w, FieldConstRef<Prims>& w_gas,
                            FieldConstRef<double>& cs, int i, int j, int k, double gas_floor, int bound) {

    if ((i < g.Nghost+1 && !(bound & BoundaryFlags::set_ext_R_inner)) || (i > g.NR+g.Nghost-1 && !(bound & BoundaryFlags::set_ext_R_outer))) {return 0.;}
    else if ((w_gas(i-1,j).rho <= 1.1*gas_floor || w_gas(i,j).rho <= 1.1*gas_floor)) {return 0.;}

    int kD = wrap(k, D.Nd) ;

    fluxes fi, fj;

    fi = left_side_flux(g, D, i, j, kD) ;
    double flux = 0.;

    if (w_gas(i,j+1).rho <= 1.1*gas_floor || w_gas(i-1,j-1).rho <= 1.1*gas_floor) {
        flux += - fi.R.R * (w(i,j,k).rho/w_gas(i,j).rho - w(i-1,j,k).rho/w_gas(i-1,j).rho);
    }
    else {
        flux += - (1 - fi.w.R) * fi.R.R * (w(i,j,k).rho/w_gas(i,j).rho - w(i-1,j,k).rho/w_gas(i-1,j).rho);

        flux += - (1 - fi.w.R) * fi.R.Z * (w(i,j,k).rho/w_gas(i,j).rho - w(i,j+1,k).rho/w_gas(i,j+1).rho);

        fj = right_side_flux(g, D, i-1, j, kD) ;


        flux += - fj.w.R * fj.R.R * (w(i,j,k).rho/w_gas(i,j).rho - w(i-1,j,k).rho/w_gas(i-1,j).rho);

        flux += - fj.w.R * fj.R.Z * (w(i-1,j-1,k).rho/w_gas(i-1,j-1).rho - w(i-1,j,k).rho/w_gas(i-1,j).rho);
    }
    double Flim = 0.5*(w(i,j,k).rho+w(i-1,j,k).rho) * cs(i,j);

    flux = flux * pow(1+pow(flux/Flim,10.),-1./10.);

    return flux;
}

__device__
double compute_diff_fluxZ(GridRef& g, Field3DConstRef<double>& D, Field3DConstRef<Prims>& w, FieldConstRef<Prims>& w_gas,
                            FieldConstRef<double>& cs, int i, int j, int k, double gas_floor, int bound) {

    if ((j < g.Nghost+1 && !(bound & BoundaryFlags::set_ext_Z_inner)) || (j > g.Nphi+g.Nghost-1 && !(bound & BoundaryFlags::set_ext_Z_outer))) { return 0.; }
    else if ((w_gas(i,j-1).rho <= 1.1*gas_floor || w_gas(i,j).rho <= 1.1*gas_floor)) {return 0.;}

    int kD = wrap(k, D.Nd) ;

    fluxes fi, fj;

    fi = right_side_flux(g, D, i, j, kD) ;
    double flux = 0.;

    if (w_gas(i+1,j).rho <= 1.1*gas_floor || w_gas(i-1,j-1).rho <= 1.1*gas_floor) {
        flux += - fi.Z.Z * (w(i,j,k).rho/w_gas(i,j).rho - w(i,j-1,k).rho/w_gas(i,j-1).rho);
    }
    else {
        flux += - (1-fi.w.Z) * fi.Z.R * (w(i,j,k).rho/w_gas(i,j).rho - w(i+1,j,k).rho/w_gas(i+1,j).rho);
        flux += - (1-fi.w.Z) * fi.Z.Z * (w(i,j,k).rho/w_gas(i,j).rho - w(i,j-1,k).rho/w_gas(i,j-1).rho);

        fj = left_side_flux(g, D, i, j-1, kD) ;

        flux += - fj.w.Z * fj.Z.Z * (w(i,j,k).rho/w_gas(i,j).rho - w(i,j-1,k).rho/w_gas(i,j-1).rho);
        flux += - fj.w.Z * fj.Z.R * (w(i-1,j-1,k).rho/w_gas(i-1,j-1).rho - w(i,j-1,k).rho/w_gas(i,j-1).rho);
    }
    double Flim = 0.5*(w(i,j,k).rho+w(i,j-1,k).rho) * cs(i,j);

    flux = flux * pow(1+pow(flux/Flim,10.),-1./10.);

    return flux;
}

__device__ __host__ inline
Quants construct_fluxes(double v_l, double v_r, double v_av, double w_l[4], double w_r[4]) {

    if (v_l <= 0 && v_r >= 0) {
        return {0.,0.,0.,0.};
    }
    else {

        if (v_av > 0.) {
            double m_l = w_l[0] * v_l ;
            return {m_l, w_l[1] * m_l, w_l[2] * m_l, w_l[3] * m_l} ;
        }

        else if (v_av < 0.) {
            double m_r = w_r[0] * v_r ;
            return {m_r, w_r[1] * m_r, w_r[2] * m_r, w_r[3] * m_r} ;
        }

        else {  //if (v_av == 0.) {
            double m_l = w_l[0] * v_l ;
            double m_r = w_r[0] * v_r ;
            return {0.5*(       m_l +        m_r), 0.5*(w_l[1]*m_l + w_r[1]*m_r),
                    0.5*(w_l[2]*m_l + w_r[2]*m_r), 0.5*(w_l[3]*m_l + w_r[3]*m_r)};
        }
    }
}


__device__ __host__ inline
void add_diffive_fluxes(double w_l[4], double w_r[4], Quants& flux, double diff_flux) {

    if (diff_flux > 0) {
        flux.rho += diff_flux;
        flux.mom_R += w_l[1]*diff_flux;
        flux.amom_phi += w_l[2]*diff_flux;
        flux.mom_Z += w_l[3]*diff_flux;
    }
    else {
        flux.rho += diff_flux;
        flux.mom_R += w_r[1]*diff_flux;
        flux.amom_phi += w_r[2]*diff_flux;
        flux.mom_Z += w_r[3]*diff_flux;
    }
}

/* Flux through the R (radial=true) or Z face between cell (i,j) and its
 * neighbour on the left, (i-1,j) or (i,j-1). The face states are the cell
 * values (donor cell) or, for van_leer, reconstructed with the Van Leer
 * slopes. diff_flux is the diffusive mass flux, used if do_diffusion.
 */
template<bool van_leer, bool radial, bool do_diffusion>
__device__ inline
Quants dust_flux(GridRef& g, Field3DConstRef<Prims>& w, int i, int j, int k, double diff_flux) {

    int il = radial ? i-1 : i ;
    int jl = radial ? j : j-1 ;

    vec n = radial ? g.face_normal_R(i,j) : g.face_normal_Z(i,j) ;

    double w_l[4], w_r[4] ;
    for (int l=0; l<4; l++) {
        w_l[l] = w(il,jl,k)[l] ;
        w_r[l] = w(i,j,k)[l] ;
    }

    if constexpr (van_leer) {
        // Distances from the cell centres to the face
        double d_l = radial ? g.Re(i)-g.Rc(i-1) : g.Ze(i,j)-g.Zc(i,j-1) ;
        double d_r = radial ? g.Re(i)-g.Rc(i)   : g.Ze(i,j)-g.Zc(i,j) ;
        for (int l=0; l<4; l++) {
            if (radial) {
                w_l[l] += vl_R(g,w,il,jl,k,l)*d_l ;
                w_r[l] += vl_R(g,w,i,j,k,l)*d_r ;
            }
            else {
                w_l[l] += vl_Z(g,w,il,jl,k,l)*d_l ;
                w_r[l] += vl_Z(g,w,i,j,k,l)*d_r ;
            }
        }
    }

    // Angular momentum per unit mass at the face
    double R_face = radial ? g.Re(i) : g.Rc(i) ;
    w_l[2] *= R_face ;
    w_r[2] *= R_face ;

    double v_l = w_l[1] * n.R + w_l[3] * n.Z;
    double v_r = w_r[1] * n.R + w_r[3] * n.Z;

    double rhorat = std::sqrt(w_r[0]/w_l[0]);
    double v_av = (v_l + rhorat * v_r) / (1. + rhorat);

    // Construct fluxes depending on sign of interface velocities
    Quants flux = construct_fluxes(v_l, v_r, v_av, w_l, w_r);
    if (do_diffusion)
        add_diffive_fluxes(w_l, w_r, flux, diff_flux);
    return flux ;
}

template<bool van_leer, bool do_diffusion>
__global__ void _calc_fluxes(GridRef g, Field3DConstRef<Prims> w, FieldConstRef<Prims> w_gas, FieldConstRef<double> cs,
                             Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ, Field3DConstRef<double> D, double gas_floor, int bound) {

    Stride t = stride3D() ;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost+1; i+=t.di) {
        for (int j=t.j+g.Nghost; j<g.Nphi+g.Nghost+1; j+=t.dj) {
            for (int k=t.k; k<w.Nd; k+=t.dk) {

                double diff_flux = 0;
                if (do_diffusion)
                    diff_flux = compute_diff_fluxR(g, D, w, w_gas, cs, i, j, k, gas_floor, bound);
                fluxR(i,j,k) = dust_flux<van_leer, true, do_diffusion>(g, w, i, j, k, diff_flux);

                if (do_diffusion)
                    diff_flux = compute_diff_fluxZ(g, D, w, w_gas, cs, i, j, k, gas_floor, bound);
                fluxZ(i,j,k) = dust_flux<van_leer, false, do_diffusion>(g, w, i, j, k, diff_flux);
            }
        }
    }
}

// Net flux of quantity l into cell (i,j): fR and fZ are indexed by (i, j, k...)
template<typename F, typename... K>
__device__ inline
double flux_div(GridRef& g, F& fR, F& fZ, int i, int j, int l, K... k) {
    return (fR(i,j,k...)[l] * g.area_R(i,j) - fR(i+1,j,k...)[l] * g.area_R(i+1,j))
         + (fZ(i,j,k...)[l] * g.area_Z(i,j) - fZ(i,j+1,k...)[l] * g.area_Z(i,j+1));
}

__global__ void _update_quants(GridRef g, Field3DRef<Quants> q_mids, Field3DRef<Quants> q, double dt,
                                        Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ) {

    Stride t = stride3D() ;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost; i+=t.di) {
        for (int j=t.j+g.Nghost; j<g.Nphi+g.Nghost; j+=t.dj) {
            for (int k=t.k; k<q.Nd; k+=t.dk) {
                for (int l=0; l<4; l++) {
                    double df = flux_div(g, fluxR, fluxZ, i, j, l, k) ;
                    q_mids(i,j,k)[l] = q(i,j,k)[l] + (dt/g.volume(i,j))*df;
                }
            }
        }
    }
}

// Dust and its ice tracers (one per species). The momentum of each dust size
// is shared between the dust and all of its ice in proportion to their mass.
__global__ void _update_quants(GridRef g, Field3DRef<Quants> q_mids, Field3DRef<Quants> q, Field4DRef<Quants> q_mids_trac, Field4DRef<Quants> q_trac, double dt,
                                        Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ, Field4DRef<Quants> fluxR_trac, Field4DRef<Quants> fluxZ_trac) {

    Stride t = stride3D() ;

    int Ns = q_trac.Ns ;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost; i+=t.di) {
        for (int j=t.j+g.Nghost; j<g.Nphi+g.Nghost; j+=t.dj) {
            for (int k=t.k; k<q.Nd; k+=t.dk) {
                double df = flux_div(g, fluxR, fluxZ, i, j, 0, k) ;
                q_mids(i,j,k).rho = q(i,j,k).rho + (dt/g.volume(i,j))*df;

                double rho_tot = q_mids(i,j,k).rho ;
                for (int s=0; s<Ns; s++) {
                    df = flux_div(g, fluxR_trac, fluxZ_trac, i, j, 0, s, k) ;
                    q_mids_trac(i,j,s,k).rho = q_trac(i,j,s,k).rho + (dt/g.volume(i,j))*df;
                    rho_tot += q_mids_trac(i,j,s,k).rho ;
                }

                for (int l=1; l<4; l++) {
                    df = flux_div(g, fluxR, fluxZ, i, j, l, k) ;
                    double mom_tot = q(i,j,k)[l] + (dt/g.volume(i,j))*df;

                    for (int s=0; s<Ns; s++) {
                        df = flux_div(g, fluxR_trac, fluxZ_trac, i, j, l, s, k) ;
                        mom_tot += q_trac(i,j,s,k)[l] + (dt/g.volume(i,j))*df;
                    }

                    q_mids(i,j,k)[l] = mom_tot * q_mids(i,j,k).rho/rho_tot;
                    for (int s=0; s<Ns; s++)
                        q_mids_trac(i,j,s,k)[l] = mom_tot * q_mids_trac(i,j,s,k).rho/rho_tot;
                }
            }
        }
    }
}

/* Mask the flux through a boundary face: none passes a reflecting boundary
 * and only outflow an open one, while an externally set boundary is left
 * alone. Inflow is flux.rho*inflow_sign > 0.
 */
__device__ inline
void mask_boundary_flux(Quants& flux, int bound, int open_flag, int ext_flag, double inflow_sign) {
    if (bound & open_flag) {
        if (inflow_sign*flux.rho > 0)
            flux = {0.,0.,0.,0.};
    }
    else if (!(bound & ext_flag)) {
        flux = {0.,0.,0.,0.};
    }
}

__global__ void _set_boundary_flux(GridRef g, int bound, Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ) {

    Stride t = stride3D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=t.j; j<g.Nphi+2*g.Nghost; j+=t.dj) {
            for (int k=t.k; k<fluxR.Nd; k+=t.dk) {
                if (i <= g.Nghost)
                    mask_boundary_flux(fluxR(i,j,k), bound, BoundaryFlags::open_R_inner, BoundaryFlags::set_ext_R_inner, 1.) ;
                if (j >= g.Nphi+g.Nghost)
                    mask_boundary_flux(fluxZ(i,j,k), bound, BoundaryFlags::open_Z_outer, BoundaryFlags::set_ext_Z_outer, -1.) ;
                if (i >= g.NR+g.Nghost)
                    mask_boundary_flux(fluxR(i,j,k), bound, BoundaryFlags::open_R_outer, BoundaryFlags::set_ext_R_outer, -1.) ;
                if (j <= g.Nghost)
                    mask_boundary_flux(fluxZ(i,j,k), bound, BoundaryFlags::open_Z_inner, BoundaryFlags::set_ext_Z_inner, 1.) ;
            }
        }
    }
}

template<typename T>
__global__ void _initialize_active_cells(GridRef g, Field3DConstRef<T> w, FieldConstRef<Prims> w_gas, Field3DRef<int> active, double floor) {

    Stride t = stride3D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=t.j; j<g.Nphi+2*g.Nghost; j+=t.dj) {
            for (int k=t.k; k<active.Nd; k+=t.dk) {
                active(i,j,k) = get_rho(w(i,j,k)) > (floor * w_gas(i,j).rho);
            }
        }
    }
}

__global__
void _update_active_cells(GridRef g, Field3DRef<Prims> w_dust,
                          FieldConstRef<Prims> w_gas, Field3DRef<int> active,
                          double floor, double reactivation_factor) {

    Stride t = stride3D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=t.j; j<g.Nphi+2*g.Nghost; j+=t.dj) {
            for (int k=t.k; k<active.Nd; k+=t.dk) {
                double rho_floor = floor * w_gas(i,j).rho;
                if (w_dust(i,j,k).rho <= rho_floor) {
                    // Reset the velocity when a cell is de-activated.
                    if (active(i,j,k)) {
                        w_dust(i,j,k).v_R = 0;
                        w_dust(i,j,k).v_phi = w_gas(i,j).v_phi;
                        w_dust(i,j,k).v_Z = 0;
                    }
                    active(i,j,k) = 0;
                } else if (w_dust(i,j,k).rho > reactivation_factor * rho_floor) {
                    active(i,j,k) = 1;
                }
            }
        }
    }
}

// Don't allow mass to leave inactive cells. active is indexed by entry
// wrap(k, active.Nd).
__global__ void _zero_inactive_fluxes(GridRef g, Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ, Field3DConstRef<int> active) {

    Stride t = stride3D() ;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost; i+=t.di) {
        for (int j=t.j+g.Nghost; j<g.Nphi+g.Nghost; j+=t.dj) {
            for (int k=t.k; k<fluxR.Nd; k+=t.dk) {
                if (!active(i,j,wrap(k, active.Nd))) {
                    if (fluxR(i,j,k).rho < 0) {
                        fluxR(i,j,k) = {0.,0.,0.,0.};
                    }
                    if (fluxZ(i,j,k).rho < 0) {
                        fluxZ(i,j,k) = {0.,0.,0.,0.};
                    }
                    if (fluxR(i+1,j,k).rho > 0) {
                        fluxR(i+1,j,k) = {0.,0.,0.,0.};
                    }
                    if (fluxZ(i,j+1,k).rho > 0) {
                        fluxZ(i,j+1,k) = {0.,0.,0.,0.};
                    }
                }
            }
        }
    }
}

void DustDynamics::compute_fluxes(
        Grid& g, Field3DRef<Prims> w, const Field<Prims>& w_gas,
        Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ,
        Field3DConstRef<double> D, Field3DConstRef<int> active, bool van_leer)
{
    DustLaunch L = dust_launch(g, w.Nd) ;

    set_dust_boundaries(g, w, _boundary, L.blocks, L.threads);

    if (van_leer) {
        if (_DoDiffusion)
            _calc_fluxes<true,true><<<L.blocks,L.threads>>>(g, w, w_gas, _cs, fluxR, fluxZ, D, _gas_floor, _boundary);
        else
            _calc_fluxes<true,false><<<L.blocks,L.threads>>>(g, w, w_gas, _cs, fluxR, fluxZ, D, _gas_floor, _boundary);
    }
    else {
        if (_DoDiffusion)
            _calc_fluxes<false,true><<<L.blocks,L.threads>>>(g, w, w_gas, _cs, fluxR, fluxZ, D, _gas_floor, _boundary);
        else
            _calc_fluxes<false,false><<<L.blocks,L.threads>>>(g, w, w_gas, _cs, fluxR, fluxZ, D, _gas_floor, _boundary);
    }
    check_CUDA_errors("_calc_fluxes") ;

    _set_boundary_flux<<<L.blocks,L.threads>>>(g, _boundary, fluxR, fluxZ);
    check_CUDA_errors("_set_boundary_flux") ;
    _zero_inactive_fluxes<<<L.blocks,L.threads>>>(g, fluxR, fluxZ, active);
    check_CUDA_errors("_zero_inactive_fluxes") ;
}

static void calc_conserved(Grid& g, Field3DRef<Quants> q, Field3DRef<Prims> w) {
    DustLaunch L = dust_launch(g, w.Nd) ;
    _calc_conserved<<<L.blocks,L.threads>>>(g, q, w);
    check_CUDA_errors("_calc_conserved") ;
}

template<typename T>
static void fix_negative_density(Grid& g, Field3DRef<T> w, const Field<Prims>& w_gas, double floor) {
    DustLaunch L = dust_launch(g, w.Nd) ;
    _fix_negative_density<<<L.blocks,L.threads>>>(g, w, FieldConstRef<Prims>(w_gas), floor);
    check_CUDA_errors("_fix_negative_density") ;
}

static void update_active_cells(Grid& g, Field3DRef<Prims> w, const Field<Prims>& w_gas,
                                Field3DRef<int> active, double floor) {
    constexpr double reactivation_factor = 1.1;
    DustLaunch L = dust_launch(g, w.Nd) ;
    _update_active_cells<<<L.blocks,L.threads>>>(g, w, w_gas, active, floor, reactivation_factor);
    check_CUDA_errors("_update_active_cells") ;
}

void DustDynamics::update_quants_and_sources(Grid& g, Field3D<Prims>& w, Field3D<Quants>& q_mids, Field3D<Quants>& q, const Field<Prims>& w_gas,
                                            double dt, Field3D<Quants>& fluxR, Field3D<Quants>& fluxZ,
                                            Field3D<int>& active) {

    DustLaunch L = dust_launch(g, w.Nd) ;

    _update_quants<<<L.blocks,L.threads>>>(g, q_mids, q, dt, fluxR, fluxZ);
    check_CUDA_errors("_update_quants") ;
    _sources.source_exp(g, w, q_mids, active, dt);
    _calc_prim<<<L.blocks,L.threads>>>(g, q_mids, w);
    check_CUDA_errors("_calc_prim") ;
    fix_negative_density<Prims>(g, w, w_gas, _floor);
    _sources.source_imp(g, w, active, dt);

}

void DustDynamics::update_quants(Grid& g, Field3DRef<Prims> w, Field3DRef<Quants> q_mids, Field3DRef<Quants> q, const Field<Prims>& w_gas,
                                 double dt, Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ) {

    DustLaunch L = dust_launch(g, w.Nd) ;

    _update_quants<<<L.blocks,L.threads>>>(g, q_mids, q, dt, fluxR, fluxZ);
    check_CUDA_errors("_update_quants") ;
    _calc_prim<<<L.blocks,L.threads>>>(g, q_mids, w);
    check_CUDA_errors("_calc_prim") ;
    // Used for the vapour tracers: floor at the tracer floor (as for the ice
    // and the vapour's active cells), not the dust floor, which would create
    // vapour (equal amounts of every species) wherever the vapour undershoots.
    fix_negative_density<Prims>(g, w, w_gas, 1e-100*_floor);
}


void DustDynamics::operator() (Grid& g, Field3D<Prims>& w_dust, const Field<Prims>& w_gas, double dt) {

    if (_boundary & BoundaryFlags::const_Mdot_R_inner || _boundary & BoundaryFlags::const_Mdot_R_outer) {
        throw std::runtime_error("Const Mdot BC not implemented for 2D dust, please change") ;
    }

    if (g.Nghost < 2)
        throw std::invalid_argument("Dust dynamics requires at least 2 ghost cells") ;

    int Nd = w_dust.Nd ;

    Field3D<Quants> q_mids = create_field3D<Quants>(g, Nd);
    Field3D<Quants> q = create_field3D<Quants>(g, Nd);

    Field3D<Quants> fluxR = create_field3D<Quants>(g, Nd);
    Field3D<Quants> fluxZ = create_field3D<Quants>(g, Nd);

    Field3D<int>& active = ensure_active(g, w_dust, w_gas);

    // Donor-cell stage
    compute_fluxes(g, w_dust, w_gas, fluxR, fluxZ, _D, active, false);
    calc_conserved(g, q, w_dust);

    // Update quantities a half time step and and source terms.
    update_quants_and_sources(g, w_dust, q_mids, q, w_gas, 0.5*dt, fluxR, fluxZ, active);

    // Van Leer stage
    compute_fluxes(g, w_dust, w_gas, fluxR, fluxZ, _D, active, true);

    // Update quantities a full time step and and source terms.
    update_quants_and_sources(g, w_dust, q_mids, q, w_gas, dt, fluxR, fluxZ, active);

    update_active_cells(g, w_dust, w_gas, active, _floor);
}

Field3D<int>& DustDynamics::ensure_active(const Grid& g, const Field3D<Prims>& w_dust,
                                          const Field<Prims>& w_gas, bool reinit) const {
    if (!_active) {
        _active = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                  g.Nphi+2*g.Nghost,
                                                  w_dust.Nd);
    }
    else if (!reinit) {
        return *_active ;
    }

    DustLaunch L = dust_launch(g, w_dust.Nd) ;
    _initialize_active_cells<Prims><<<L.blocks,L.threads>>>(g, w_dust, w_gas, *_active, _floor);
    check_CUDA_errors("initialize_active_cells") ;
    return *_active ;
}

void DustDynamics::reinitialize_active(Grid& g, const Field3D<Prims>& w_dust,
                                       const Field<Prims>& w_gas) {
    ensure_active(g, w_dust, w_gas, true) ;
}

Field3D<int>& DustDynamics::ensure_active_vap(const Grid& g, Molecules& mol, const Field<Prims>& w_gas) {

    int Ns = mol.num_species() ;
    if (_active_vap && (*_active_vap).Nd == Ns)
        return *_active_vap ;

    _active_vap = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                g.Nphi+2*g.Nghost,
                                                Ns);
    DustLaunch L = dust_launch(g, Ns) ;
    _initialize_active_cells<double><<<L.blocks,L.threads>>>(g, mol.vap, w_gas, *_active_vap, 1e-100*_floor);
    check_CUDA_errors("initialize_active_cells") ;
    return *_active_vap ;
}


// Time step limit from advection and diffusion over the cell
__device__ inline
double cell_CFL(GridRef& g, int i, int j, double v_R, double v_Z, double rho_g, double D,
                double CFL_adv, double CFL_diff, bool do_diffusion, double CFL_k) {

    double dtR = abs(g.dRe(i)/v_R);
    double dtZ = abs(g.dZe(i,j)/v_Z);

    double CFL_RZmin = min(dtR, dtZ);
    CFL_k = min(CFL_k, CFL_adv*CFL_RZmin);

    if (do_diffusion && D != 0) {
        dtR = abs(g.dRe(i)*g.dRe(i) * rho_g / D);
        dtZ = abs(g.dZe(i,j)*g.dZe(i,j) * rho_g / D);

        CFL_RZmin = min(dtR, dtZ);
        CFL_k = min(CFL_k, CFL_diff*CFL_RZmin);
    }
    return CFL_k ;
}

/* Time step limit of each cell, from the active dust sizes and, if active for
 * any species (active_vap may have no entries), the vapour moving with the gas.
 */
__global__
void _compute_CFL_diff(GridRef g, Field3DConstRef<Prims> w, FieldConstRef<Prims> w_gas, FieldRef<double> CFL_grid, Field3DConstRef<double> D,
                        Field3DConstRef<int> active, Field3DConstRef<int> active_vap, double CFL_adv, double CFL_diff,
                        bool do_diffusion) {

    Stride t = stride2D() ;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost; i+=t.di) {
        for (int j=t.j+g.Nghost; j<g.Nphi+g.Nghost; j+=t.dj) {
            double CFL_k = 1e308;

            // Vapour (moves with the gas), if active in this cell for any
            // species. The dust limits below apply regardless.
            bool vap_active = false;
            for (int s=0; s<active_vap.Nd; s++)
                vap_active = vap_active || active_vap(i,j,s);

            if (vap_active)
                CFL_k = cell_CFL(g, i, j, w_gas(i,j).v_R, w_gas(i,j).v_Z, w_gas(i,j).rho, D(i,j,0),
                                 CFL_adv, CFL_diff, do_diffusion, CFL_k) ;

            for (int k=0; k<w.Nd; k++) {
                if (!active(i,j,k)) { continue; }
                CFL_k = cell_CFL(g, i, j, w(i,j,k).v_R, w(i,j,k).v_Z, w_gas(i,j).rho, D(i,j,k),
                                 CFL_adv, CFL_diff, do_diffusion, CFL_k) ;
            }
            CFL_grid(i,j) = CFL_k;
        }
    }
}

double DustDynamics::CFL_limit(const Grid& g, const Field3D<Prims>& w, const Field<Prims>& w_gas,
                               const Field3D<int>* active_vap, bool debug) {

    dim3 threads(32,32) ;
    dim3 blocks((g.NR + 2*g.Nghost+31)/32,(g.Nphi + 2*g.Nghost+31)/32) ;

    Field<double> CFL_grid = create_field<double>(g);
    set_all(g, CFL_grid, std::numeric_limits<double>::max());

    Field3D<int>& active = ensure_active(g, w, w_gas) ;

    // No vapour: an empty view
    Field3DConstRef<int> vap = active_vap ? Field3DConstRef<int>(*active_vap)
                                          : Field3DConstRef<int>(Field3DConstRef<int>(active), 0, 0) ;

    _compute_CFL_diff<<<blocks,threads>>>(g, w, w_gas, CFL_grid, _D, active, vap,
                                          _CFL_adv, _CFL_diff, _DoDiffusion);
    check_CUDA_errors("_compute_CFL_diff") ;

    if (debug) {
        double dt = std::numeric_limits<double>::max() ;
        int iind=0, jind=0;
        for (int i=g.Nghost; i < g.NR+g.Nghost; i++) {
            for (int j=g.Nghost; j < g.Nphi+g.Nghost; j++) {
                if (CFL_grid(i, j)<dt) {
                    dt = CFL_grid(i, j) ;
                    iind = i;
                    jind = j;
                }
            }
        }
        std::cout << "CFL_grid: " << iind << ", " << jind << ": " << CFL_grid(iind, jind) << std::endl;
        return dt;
    }

    Reduction::scan_R_min(g, CFL_grid);

    double dt = CFL_grid(g.NR+g.Nghost-1,g.Nghost) ;
    for (int j=g.Nghost; j < g.Nphi+g.Nghost; j++) {
        dt = std::min(dt, CFL_grid(g.NR+g.Nghost-1, j)) ;
    }

    return dt;
}

double DustDynamics::get_CFL_limit(const Grid& g, const Field3D<Prims>& w, const Field<Prims>& w_gas) {
    return CFL_limit(g, w, w_gas, nullptr, false) ;
}

double DustDynamics::get_CFL_limit(const Grid& g, const Field3D<Prims>& w, const Field<Prims>& w_gas, Molecules& mol) {
    return CFL_limit(g, w, w_gas, &ensure_active_vap(g, mol, w_gas), false) ;
}

double DustDynamics::get_CFL_limit_debug(const Grid& g, const Field3D<Prims>& w, const Field<Prims>& w_gas) {
    return CFL_limit(g, w, w_gas, nullptr, true) ;
}

__device__ __host__ inline
bool _is_gas_floored(const Prims& w_g, double gas_floor) {
    return w_g.rho <= gas_floor ;
}

// Mark the height of cells where the gas has hit the floor (else a large sentinel),
// so that an inclusive min-scan over Z gives the lowest such height per radius.
__global__ void _mark_gas_floor_height(GridRef g, FieldRef<Prims> w_g, double gas_floor, FieldRef<double> height) {

    Stride t = stride2D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=t.j; j<g.Nphi+2*g.Nghost; j+=t.dj) {
            if (j >= g.Nghost && _is_gas_floored(w_g(i,j), gas_floor)) {
                height(i,j) = g.Zc(i,j) ;
            }
            else {
                height(i,j) = 1e308 ;
            }
        }
    }
}

__global__ void _extract_gas_floor_height(GridRef g, FieldRef<double> height, double* h) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.x * blockDim.x ;

    int j_last = g.Nphi + 2*g.Nghost - 1 ;
    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        h[i] = height(i, j_last) ;
    }
}

__global__ void _floor_above(GridRef g, Field3DRef<Prims> w, FieldRef<Prims> w_g, double* h, Field3DRef<int> active, double _floor) {

    Stride t = stride3D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=t.j; j<g.Nphi+2*g.Nghost; j+=t.dj) {
            for (int k=t.k; k<w.Nd; k+=t.dk) {
                if (g.Zc(i,j) > h[i] || h[i] == g.Zc(i,g.Nghost)) {
                    active(i,j,k) = 0;
                    w(i,j,k) = floored(w_g(i,j), _floor) ;
                }
            }
        }
    }
}

void DustDynamics::compute_gas_floor_height(Grid& g, Field<Prims>& w_gas, CudaArray<double>& h) const {

    Field<double> height = create_field<double>(g);

    dim3 threads(16,16) ;
    dim3 blocks((g.NR + 2*g.Nghost+15)/16,(g.Nphi + 2*g.Nghost+15)/16) ;
    _mark_gas_floor_height<<<blocks,threads>>>(g, w_gas, _gas_floor, height);
    check_CUDA_errors("_mark_gas_floor_height") ;

    Reduction::scan_Z_min(g, height);

    dim3 h_threads(32) ;
    dim3 h_blocks((g.NR + 2*g.Nghost+31)/32) ;
    _extract_gas_floor_height<<<h_blocks,h_threads>>>(g, height, h.get());
    check_CUDA_errors("_extract_gas_floor_height") ;
}

void DustDynamics::floor_above(Grid& g, Field3D<Prims>& w_dust, Field<Prims>& w_gas, CudaArray<double>& h) const {

    Field3D<int>& active = ensure_active(g, w_dust, w_gas);

    DustLaunch L = dust_launch(g, w_dust.Nd) ;
    _floor_above<<<L.blocks,L.threads>>>(g, w_dust, w_gas, h.get(), active,_floor);
}

__global__
void _enforce_floor_for_inactive(GridRef g, Field3DRef<Prims> w, FieldConstRef<Prims> w_gas, Field3DConstRef<int> active, double _floor) {

    Stride t = stride3D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=t.j; j<g.Nphi+2*g.Nghost; j+=t.dj) {
            for (int k=t.k; k<w.Nd; k+=t.dk) {
                if (!active(i,j,k)) {
                    w(i,j,k) = floored(w_gas(i,j), _floor) ;
                }
            }
        }
    }
}

void DustDynamics::enforce_floor_for_inactive(Grid& g, Field3D<Prims>& w_dust, const Field<Prims>& w_gas) const {

    Field3D<int>& active = ensure_active(g, w_dust, w_gas);

    DustLaunch L = dust_launch(g, w_dust.Nd) ;
    _enforce_floor_for_inactive<<<L.blocks,L.threads>>>(g, w_dust, w_gas, active, _floor);
    check_CUDA_errors("_enforce_floor_for_inactive") ;
}

// Ice-vapour dynamics
//
// The ice of each species is advected as a tracer of the dust: w_trac and
// the tracer quantities are Field4Ds holding the dust's size bins for each
// species. All species are transported at once on the flat() view (entry
// s*Nd + k), which uses the dust's D and active cells for bin k (see wrap),
// and _update_quants shares the momentum of each dust size between the dust
// and all of its ice. The vapours move with the gas, all species at once with
// D(i,j,0).

__global__ void _init_tracer_prims(GridRef g, Field3DRef<Prims> w, FieldConstRef<Prims> wg, Field4DRef<Prims> w_trac, Field3DRef<Prims> w_trac_vap, MoleculesRef mol) {

    Stride t = stride3D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        for (int j=t.j; j<g.Nphi+2*g.Nghost; j+=t.dj) {

            // The vapours, once per cell
            if (t.k == 0) {
                for (int s=0; s<mol.Ns; s++) {
                    w_trac_vap(i,j,s).rho = mol.vap(i,j,s);

                    for (int l=1; l<4; l++) {
                        w_trac_vap(i,j,s)[l] = wg(i,j)[l];
                    }
                }
            }

            for (int k=t.k; k<w.Nd; k+=t.dk) {
                for (int s=0; s<mol.Ns; s++) {
                    w_trac(i,j,s,k).rho = mol.ice(i,j,s,k);
                    for (int l=1; l<4; l++) {
                        w_trac(i,j,s,k)[l] = w(i,j,k)[l];
                    }
                }
            }
        }
    }

}

__global__ void _update_tracers(GridRef g, Field3DRef<Quants> w_trac, FieldConstRef<Prims> w_gas, Field3DRef<double> tracers, double floor) {

    Stride t = stride3D() ;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost; i+=t.di) {
        for (int j=t.j+g.Nghost; j<g.Nphi+g.Nghost; j+=t.dj) {
            for (int k=t.k; k<w_trac.Nd; k+=t.dk) {

                double f = w_trac(i,j,k).rho / (floor * w_gas(i,j).rho) ;
                if (f < 1.1) {
                    tracers(i,j,k) = w_gas(i,j).rho * floor;
                }
                else{
                    tracers(i,j,k) = w_trac(i,j,k).rho;
                }

            }
        }
    }

}

__global__ void _update_tracer_vap(GridRef g, Field3DRef<Prims> w_trac, MoleculesRef mol) {

    Stride t = stride2D() ;

    for (int i=t.i+g.Nghost; i<g.NR+g.Nghost; i+=t.di) {
        for (int j=t.j+g.Nghost; j<g.Nphi+g.Nghost; j+=t.dj) {
            for (int s=0; s<mol.Ns; s++) {
                mol.vap(i,j,s) = w_trac(i,j,s).rho;
            }
        }
    }

}

/* _copy_dust_vels
 *
 * Set the ice primitives for the Van Leer stage: densities from the half-step
 * update, velocities from the dust.
 *
 * The half-step update writes only interior cells, so the ghost densities in
 * qtrac are empty. Ghosts at externally set boundaries therefore keep the
 * densities _init_tracer_prims copied from mol.ice (the caller's values);
 * otherwise ice crossing those boundaries would be lost. Elsewhere the ghost
 * densities are copied as before: no flux passes those faces except outflow.
 */
__global__ void _copy_dust_vels(GridRef g, Field3DRef<Prims> wd, Field4DRef<Prims> wtrac, Field4DRef<Quants> qtrac, int bound) {

    Stride t = stride3D() ;

    for (int i=t.i; i<g.NR+2*g.Nghost; i+=t.di) {
        bool ext_R = (i < g.Nghost && (bound & BoundaryFlags::set_ext_R_inner)) ||
                     (i >= g.NR+g.Nghost && (bound & BoundaryFlags::set_ext_R_outer)) ;
        for (int j=t.j; j<g.Nphi+2*g.Nghost; j+=t.dj) {
            bool ext = ext_R ||
                       (j < g.Nghost && (bound & BoundaryFlags::set_ext_Z_inner)) ||
                       (j >= g.Nphi+g.Nghost && (bound & BoundaryFlags::set_ext_Z_outer)) ;
            for (int k=t.k; k<wd.Nd; k+=t.dk) {
                for (int s=0; s<wtrac.Ns; s++) {
                    if (!ext)
                        wtrac(i,j,s,k).rho = qtrac(i,j,s,k).rho;
                    for (int l=1; l<4; l++) {
                        wtrac(i,j,s,k)[l] = wd(i,j,k)[l];
                    }
                }
            }
        }
    }
}

void DustDynamics::operator() (Grid& g, Field3D<Prims>& w_dust, const Field<Prims>& w_gas, double dt, Molecules& mol, SizeGrid& sizes) {

    if (g.Nghost < 2)
        throw std::invalid_argument("Dust dynamics requires at least 2 ghost cells") ;
    if (mol.num_dust() != w_dust.Nd)
        throw std::invalid_argument("DustDynamics: the molecules must have the number of grain sizes of the dust") ;

    int Nd = w_dust.Nd, Ns = mol.num_species() ;

    Field3D<Quants> q_mids = create_field3D<Quants>(g, Nd);
    Field3D<Quants> q = create_field3D<Quants>(g, Nd);
    Field4D<Quants> q_mids_trac = create_field4D<Quants>(g, Ns, Nd);
    Field4D<Quants> q_trac = create_field4D<Quants>(g, Ns, Nd);

    Field3D<Quants> fluxR = create_field3D<Quants>(g, Nd);
    Field3D<Quants> fluxZ = create_field3D<Quants>(g, Nd);
    Field4D<Quants> fluxR_trac = create_field4D<Quants>(g, Ns, Nd);
    Field4D<Quants> fluxZ_trac = create_field4D<Quants>(g, Ns, Nd);

    DustLaunch L = dust_launch(g, Nd) ;

    // Initialise tracers

    Field4D<Prims> w_trac = create_field4D<Prims>(g, Ns, Nd);
    Field3D<Prims> w_trac_vap = create_field3D<Prims>(g, Ns);
    _init_tracer_prims<<<L.blocks,L.threads>>>(g, w_dust, w_gas, w_trac, w_trac_vap, mol);
    check_CUDA_errors("_init_tracer_prims") ;

    Field3D<int>& active = ensure_active(g, w_dust, w_gas);

    // The dust's D and active cells, with exactly Nd entries, so that ice
    // entry s*Nd + k wraps to bin k
    Field3DConstRef<double> D_ice(Field3DConstRef<double>(_D), 0, Nd) ;
    Field3DConstRef<int> active_ice(Field3DConstRef<int>(active), 0, Nd) ;

    // Fluxes of the dust and all the ice tracers
    auto compute_all_fluxes = [&](bool van_leer) {
        compute_fluxes(g, w_dust, w_gas, fluxR, fluxZ, _D, active, van_leer);
        compute_fluxes(g, w_trac.flat(), w_gas, fluxR_trac.flat(), fluxZ_trac.flat(), D_ice, active_ice, van_leer);
    } ;

    // Update the dust and ice quantities by dt_s, with the source terms. The
    // sizes are updated for the new densities (after flooring) before the
    // implicit drag needs t_stop.
    auto update_with_sources = [&](double dt_s) {
        _update_quants<<<L.blocks,L.threads>>>(g, q_mids, q, q_mids_trac, q_trac, dt_s, fluxR, fluxZ, fluxR_trac, fluxZ_trac);
        check_CUDA_errors("_update_quants") ;

        _sources.source_exp(g, w_dust, q_mids, active, dt_s);
        _calc_prim<<<L.blocks,L.threads>>>(g, q_mids, w_dust);
        check_CUDA_errors("_calc_prim") ;
        fix_negative_density<Prims>(g, w_dust, w_gas, _floor);
        fix_negative_density<Quants>(g, q_mids_trac.flat(), w_gas, 1e-100*_floor);

        sizes.update_sizes(w_gas, w_dust, q_mids_trac.flat());

        _sources.source_imp(g, w_dust, active, dt_s);
    } ;

    // Donor-cell stage, and update a half time step

    compute_all_fluxes(false);
    calc_conserved(g, q, w_dust);
    calc_conserved(g, q_trac.flat(), w_trac.flat());

    update_with_sources(dt/2.);

    // Copy dust velocities to tracers
    set_dust_boundaries(g, w_dust, _boundary, L.blocks, L.threads);
    _copy_dust_vels<<<L.blocks,L.threads>>>(g, w_dust, w_trac, q_mids_trac, _boundary);
    check_CUDA_errors("_copy_dust_vels") ;

    fix_negative_density<Prims>(g, w_trac.flat(), w_gas, 1e-100*_floor);

    // Van Leer stage, and update a full time step

    compute_all_fluxes(true);
    update_with_sources(dt);

    // Update tracers

    DustLaunch L_trac = dust_launch(g, Ns*Nd) ;
    _update_tracers<<<L_trac.blocks,L_trac.threads>>>(g, q_mids_trac.flat(), w_gas, mol.ice.flat(), 1e-100*_floor);
    check_CUDA_errors("_update_tracers") ;

    update_active_cells(g, w_dust, w_gas, active, _floor);

    // Vapour update, all species at once, with D(i,j,0)

    Field3D<Quants> q_mids_vap = create_field3D<Quants>(g, Ns);
    Field3D<Quants> q_vap = create_field3D<Quants>(g, Ns);

    Field3D<Quants> fluxZ_vap = create_field3D<Quants>(g, Ns);
    Field3D<Quants> fluxR_vap = create_field3D<Quants>(g, Ns);

    Field3D<int>& active_vap = ensure_active_vap(g, mol, w_gas) ;
    Field3DConstRef<double> D_vap(Field3DConstRef<double>(_D), 0, 1) ;

    compute_fluxes(g, w_trac_vap, w_gas, fluxR_vap, fluxZ_vap, D_vap, active_vap, false);
    calc_conserved(g, q_vap, w_trac_vap);
    update_quants(g, w_trac_vap, q_mids_vap, q_vap, w_gas, 0.5*dt, fluxR_vap, fluxZ_vap);

    compute_fluxes(g, w_trac_vap, w_gas, fluxR_vap, fluxZ_vap, D_vap, active_vap, true);
    update_quants(g, w_trac_vap, q_mids_vap, q_vap, w_gas, dt, fluxR_vap, fluxZ_vap);

    dim3 threads2D(32,32,1) ;
    dim3 blocks2D((g.NR + 2*g.Nghost+31)/32,(g.Nphi + 2*g.Nghost+31)/32,1) ;
    _update_tracer_vap<<<blocks2D, threads2D>>>(g, w_trac_vap, mol);
    check_CUDA_errors("_update_tracer_vap") ;

    update_active_cells(g, w_trac_vap, w_gas, active_vap, 1e-100*_floor);
}
