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

/* _set_boundaries
 *
 * Fill the ghost cells at the vertical (radial=false) or radial (radial=true)
 * boundaries, including the corners. Launched once for each, vertical first
 * (see set_dust_boundaries): each pass reads only cells the other pass writes,
 * so the corners are set deterministically.
 */
__global__
void _set_boundaries(GridRef g, Field3DRef<Prims> w, int bound, bool radial) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            for (int k=kidx; k<w.Nd; k+=kstride) {

                if (radial && i < g.Nghost) {
                    if (bound & BoundaryFlags::open_R_inner) {  //outflow
                        if (w(g.Nghost,j,k).v_R < 0.) {
                            w(i,j,k) = w(g.Nghost,j,k) ;
                        }
                        else {
                            w(i,j,k) = w(2*g.Nghost-1-i,j,k) ;
                            w(i,j,k).v_R *= -1 ;
                        }
                    }
                    else if (bound & BoundaryFlags::set_ext_R_inner) {} //set externally (e.g. inflow)
                    else {  //reflecting
                        w(i,j,k) = w(2*g.Nghost-1-i,j,k) ;
                        w(i,j,k).v_R *= -1 ;
                    }
                }

                if (!radial && j>=g.Nphi+g.Nghost) {
                    if (bound & BoundaryFlags::open_Z_outer) {
                        if (w(i,g.Nphi+g.Nghost-1,k).v_R*g.face_normal_Z(i,g.Nphi+g.Nghost).R + 
                            w(i,g.Nphi+g.Nghost-1,k).v_Z*g.face_normal_Z(i,g.Nphi+g.Nghost).Z > 0.) {
                                
                            w(i,j,k) = w(i,g.Nphi+g.Nghost-1,k) ;
                        }
                        else {
                            w(i,j,k)[0] = w(i,2*(g.Nphi+g.Nghost)-1-j,k)[0];
                            w(i,j,k)[1] = w(i,2*(g.Nphi+g.Nghost)-1-j,k)[1] * (g.cos_th(g.Nphi+g.Nghost)*g.cos_th(g.Nphi+g.Nghost) - g.sin_th(g.Nphi+g.Nghost)*g.sin_th(g.Nphi+g.Nghost)) 
                                            + 2.*w(i,2*(g.Nphi+g.Nghost)-1-j,k)[3]*g.sin_th(g.Nphi+g.Nghost)*g.cos_th(g.Nphi+g.Nghost);
                            w(i,j,k)[2] = w(i,2*(g.Nphi+g.Nghost)-1-j,k)[2];
                            w(i,j,k)[3] = w(i,2*(g.Nphi+g.Nghost)-1-j,k)[3] * (-g.cos_th(g.Nphi+g.Nghost)*g.cos_th(g.Nphi+g.Nghost) + g.sin_th(g.Nphi+g.Nghost)*g.sin_th(g.Nphi+g.Nghost))
                                        + 2.*w(i,2*(g.Nphi+g.Nghost)-1-j,k)[1]*g.sin_th(g.Nphi+g.Nghost)*g.cos_th(g.Nphi+g.Nghost);                           
                        }
                    }
                    else if (bound & BoundaryFlags::set_ext_Z_outer) {} //set externally (e.g. inflow)
                    else {
                        w(i,j,k)[0] = w(i,2*(g.Nphi+g.Nghost)-1-j,k)[0];
                        w(i,j,k)[1] = w(i,2*(g.Nphi+g.Nghost)-1-j,k)[1] * (g.cos_th(g.Nphi+g.Nghost)*g.cos_th(g.Nphi+g.Nghost) - g.sin_th(g.Nphi+g.Nghost)*g.sin_th(g.Nphi+g.Nghost)) 
                                        + 2.*w(i,2*(g.Nphi+g.Nghost)-1-j,k)[3]*g.sin_th(g.Nphi+g.Nghost)*g.cos_th(g.Nphi+g.Nghost);
                        w(i,j,k)[2] = w(i,2*(g.Nphi+g.Nghost)-1-j,k)[2];
                        w(i,j,k)[3] = w(i,2*(g.Nphi+g.Nghost)-1-j,k)[3] * (-g.cos_th(g.Nphi+g.Nghost)*g.cos_th(g.Nphi+g.Nghost) + g.sin_th(g.Nphi+g.Nghost)*g.sin_th(g.Nphi+g.Nghost))
                                        + 2.*w(i,2*(g.Nphi+g.Nghost)-1-j,k)[1]*g.sin_th(g.Nphi+g.Nghost)*g.cos_th(g.Nphi+g.Nghost);
                    }
                }        

                if (radial && i>=g.NR+g.Nghost) {
                    if (bound & BoundaryFlags::open_R_outer) {
                        if (w(g.NR+g.Nghost-1,j,k).v_R > 0.) {
                            w(i,j,k) = w(g.NR+g.Nghost-1,j,k);
                        }
                        else {
                            w(i,j,k) = w(g.NR+g.Nghost-1,j,k);
                            w(i,j,k).v_R *= -1 ;
                        }
                    }
                    else if (bound & BoundaryFlags::set_ext_R_outer) {} //set externally (e.g. inflow)
                    else {
                        w(i,j,k) = w(g.NR+g.Nghost-1,j,k);
                        w(i,j,k).v_R *= -1 ;
                    }
                }    
                
                if (!radial && j < g.Nghost) {
                    if (bound & BoundaryFlags::open_Z_inner) {  
                        if (w(i,g.Nghost,k).v_R*g.face_normal_Z(i,g.Nghost).R + 
                            w(i,g.Nghost,k).v_Z*g.face_normal_Z(i,g.Nghost).Z < 0.) {

                            w(i,j,k) = w(i,g.Nghost,k);
                        }
                        else {
                            w(i,j,k)[0] = w(i,2*g.Nghost-1-j,k)[0];
                            w(i,j,k)[1] = w(i,2*g.Nghost-1-j,k)[1] * (g.cos_th(g.Nghost)*g.cos_th(g.Nghost) - g.sin_th(g.Nghost)*g.sin_th(g.Nghost)) 
                                            + 2.*w(i,2*g.Nghost-1-j,k)[3]*g.sin_th(g.Nghost)*g.cos_th(g.Nghost);
                            w(i,j,k)[2] = w(i,2*g.Nghost-1-j,k)[2];
                            w(i,j,k)[3] = w(i,2*g.Nghost-1-j,k)[3] * (-g.cos_th(g.Nghost)*g.cos_th(g.Nghost) + g.sin_th(g.Nghost)*g.sin_th(g.Nghost))
                                        + 2.*w(i,2*g.Nghost-1-j,k)[1]*g.sin_th(g.Nghost)*g.cos_th(g.Nghost);                         
                        }
                        
                    }
                    else if (bound & BoundaryFlags::set_ext_Z_inner) {} //set externally (e.g. inflow)
                    else {  
                        w(i,j,k)[0] = w(i,2*g.Nghost-1-j,k)[0];
                        w(i,j,k)[1] = w(i,2*g.Nghost-1-j,k)[1] * (g.cos_th(g.Nghost)*g.cos_th(g.Nghost) - g.sin_th(g.Nghost)*g.sin_th(g.Nghost)) 
                                        + 2.*w(i,2*g.Nghost-1-j,k)[3]*g.sin_th(g.Nghost)*g.cos_th(g.Nghost);
                        w(i,j,k)[2] = w(i,2*g.Nghost-1-j,k)[2];
                        w(i,j,k)[3] = w(i,2*g.Nghost-1-j,k)[3] * (-g.cos_th(g.Nghost)*g.cos_th(g.Nghost) + g.sin_th(g.Nghost)*g.sin_th(g.Nghost))
                                        + 2.*w(i,2*g.Nghost-1-j,k)[1]*g.sin_th(g.Nghost)*g.cos_th(g.Nghost);
                        // w(i,j,k)[1] = w(i,2*g.Nghost-1-j,k)[1];
                        // w(i,j,k)[2] = w(i,2*g.Nghost-1-j,k)[2];
                        // w(i,j,k)[3] = -w(i,2*g.Nghost-1-j,k)[3];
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

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {   
            for (int k=kidx; k<q.Nd; k+=kstride) {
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

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {   
            for (int k=kidx; k<q.Nd; k+=kstride) {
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

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {   
            for (int k=kidx; k<w.Nd; k+=kstride) {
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

__device__
double compute_diff_fluxR(GridRef& g, Field3DConstRef<double>& D, Field3DConstRef<Prims>& w, FieldConstRef<Prims>& w_gas, 
                            FieldConstRef<double>& cs, int i, int j, int k, double gas_floor, int bound) {

    if ((i < g.Nghost+1 && !(bound & BoundaryFlags::set_ext_R_inner)) || (i > g.NR+g.Nghost-1 && !(bound & BoundaryFlags::set_ext_R_outer))) {return 0.;}
    else if ((w_gas(i-1,j).rho <= 1.1*gas_floor || w_gas(i,j).rho <= 1.1*gas_floor)) {return 0.;}


    fluxes fi, fj; 
    
    fi = left_side_flux(g, D, i, j, k) ;
    double flux = 0.;

    if (w_gas(i,j+1).rho <= 1.1*gas_floor || w_gas(i-1,j-1).rho <= 1.1*gas_floor) {
        flux += - fi.R.R * (w(i,j,k).rho/w_gas(i,j).rho - w(i-1,j,k).rho/w_gas(i-1,j).rho);
    }
    else {
        flux += - (1 - fi.w.R) * fi.R.R * (w(i,j,k).rho/w_gas(i,j).rho - w(i-1,j,k).rho/w_gas(i-1,j).rho); 
        
        flux += - (1 - fi.w.R) * fi.R.Z * (w(i,j,k).rho/w_gas(i,j).rho - w(i,j+1,k).rho/w_gas(i,j+1).rho);

        fj = right_side_flux(g, D, i-1, j, k) ;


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


    fluxes fi, fj; 
    
    fi = right_side_flux(g, D, i, j, k) ;
    double flux = 0.;

    if (w_gas(i+1,j).rho <= 1.1*gas_floor || w_gas(i-1,j-1).rho <= 1.1*gas_floor) {
        flux += - fi.Z.Z * (w(i,j,k).rho/w_gas(i,j).rho - w(i,j-1,k).rho/w_gas(i,j-1).rho);        
    }
    else {
        flux += - (1-fi.w.Z) * fi.Z.R * (w(i,j,k).rho/w_gas(i,j).rho - w(i+1,j,k).rho/w_gas(i+1,j).rho);
        flux += - (1-fi.w.Z) * fi.Z.Z * (w(i,j,k).rho/w_gas(i,j).rho - w(i,j-1,k).rho/w_gas(i,j-1).rho);

        fj = left_side_flux(g, D, i, j-1, k) ;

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

template<bool do_diffusion>
__device__ __host__ inline
void dust_fluxR(GridRef& g, Field3DConstRef<Prims>& w, int i, int j, int k, Field3DRef<Quants>& fluxR, double diff_fluxR) {

    double normR = g.face_normal_R(i,j).R;
    double normZ = g.face_normal_R(i,j).Z;

    double w_l[4] = {w(i-1,j,k).rho, w(i-1,j,k).v_R, w(i-1,j,k).v_phi, w(i-1,j,k).v_Z};
    double w_r[4] = {w(i,j,k).rho, w(i,j,k).v_R, w(i,j,k).v_phi, w(i,j,k).v_Z};     

    w_l[2] *= g.Re(i) ;
    w_r[2] *= g.Re(i) ;

    double v_l, v_r ;

    v_l = w_l[1] * normR + w_l[3] * normZ;
    v_r = w_r[1] * normR + w_r[3] * normZ; 

    double rhorat = std::sqrt(w_r[0]/w_l[0]);
    double v_av = (v_l + rhorat * v_r) / (1. + rhorat);

    // Construct fluxes depending on sign of interface velocities

    fluxR(i,j,k) = construct_fluxes(v_l, v_r, v_av, w_l, w_r);
    if (do_diffusion) 
        add_diffive_fluxes(w_l, w_r, fluxR(i,j,k), diff_fluxR);
}

template<bool do_diffusion>
__device__ __host__ inline
void dust_fluxZ(GridRef& g, Field3DConstRef<Prims>& w, int i, int j, int k, Field3DRef<Quants>& fluxZ, double diff_fluxZ) {

    double normR = g.face_normal_Z(i,j).R;
    double normZ = g.face_normal_Z(i,j).Z;

    double w_l[4] = {w(i,j-1,k).rho, w(i,j-1,k).v_R, w(i,j-1,k).v_phi, w(i,j-1,k).v_Z};
    double w_r[4] = {w(i,j,k).rho, w(i,j,k).v_R, w(i,j,k).v_phi, w(i,j,k).v_Z};  

    w_l[2] *= g.Rc(i) ;
    w_r[2] *= g.Rc(i) ;

    double v_l, v_r ;
    
    v_l = w_l[1] * normR + w_l[3] * normZ;
    v_r = w_r[1] * normR + w_r[3] * normZ; 

    double rhorat = std::sqrt(w_r[0]/w_l[0]);
    double v_av = (v_l + rhorat * v_r) / (1. + rhorat);

    fluxZ(i,j,k) = construct_fluxes(v_l, v_r, v_av, w_l, w_r);
    if (do_diffusion) 
        add_diffive_fluxes(w_l, w_r, fluxZ(i,j,k), diff_fluxZ);
}

template<bool do_diffusion>
__device__ __host__ inline
void dust_flux_vlR(GridRef& g, Field3DConstRef<Prims>& w, int i, int j, int k, Field3DRef<Quants>& fluxR, double diff_fluxR) {

    double normR = g.face_normal_R(i,j).R;
    double normZ = g.face_normal_R(i,j).Z;
    double dR_l = g.Re(i)-g.Rc(i-1);
    double dR_r = g.Re(i)-g.Rc(i);

    double w_l[4] = {w(i-1,j,k).rho + vl_R(g,w,i-1,j,k,0)*dR_l, w(i-1,j,k).v_R + vl_R(g,w,i-1,j,k,1)*dR_l, 
                w(i-1,j,k).v_phi + vl_R(g,w,i-1,j,k,2)*dR_l, w(i-1,j,k).v_Z + vl_R(g,w,i-1,j,k,3)*dR_l};

    double w_r[4] = {w(i,j,k).rho + vl_R(g,w,i,j,k,0)*dR_r, w(i,j,k).v_R + vl_R(g,w,i,j,k,1)*dR_r, 
                w(i,j,k).v_phi + vl_R(g,w,i,j,k,2)*dR_r, w(i,j,k).v_Z + vl_R(g,w,i,j,k,3)*dR_r};

    w_l[2] *= g.Re(i) ;
    w_r[2] *= g.Re(i) ;
    
    double v_l, v_r;

    v_l = w_l[1] * normR + w_l[3] * normZ;
    v_r = w_r[1] * normR + w_r[3] * normZ; 

    double rhorat = std::sqrt(w_r[0]/w_l[0]);
    double v_av = (v_l + rhorat * v_r) / (1. + rhorat);

    // Construct fluxes depending on sign of interface velocities

    fluxR(i,j,k) = construct_fluxes(v_l, v_r, v_av, w_l, w_r);
    if(do_diffusion)
        add_diffive_fluxes(w_l, w_r, fluxR(i,j,k), diff_fluxR);
}

template<bool do_diffusion>
__device__ __host__ inline
void dust_flux_vlZ(GridRef& g, Field3DConstRef<Prims>& w, int i, int j, int k, Field3DRef<Quants>& fluxZ, double diff_fluxZ) {

    double normR = g.face_normal_Z(i,j).R;
    double normZ = g.face_normal_Z(i,j).Z;
    double dZ_l = g.Ze(i,j)-g.Zc(i,j-1);
    double dZ_r = g.Ze(i,j)-g.Zc(i,j);

    double w_l[4] = {w(i,j-1,k).rho + vl_Z(g,w,i,j-1,k,0)*dZ_l, w(i,j-1,k).v_R + vl_Z(g,w,i,j-1,k,1)*dZ_l, 
                w(i,j-1,k).v_phi + vl_Z(g,w,i,j-1,k,2)*dZ_l, w(i,j-1,k).v_Z + vl_Z(g,w,i,j-1,k,3)*dZ_l};

    double w_r[4] = {w(i,j,k).rho + vl_Z(g,w,i,j,k,0)*dZ_r, w(i,j,k).v_R + vl_Z(g,w,i,j,k,1)*dZ_r, 
                w(i,j,k).v_phi + vl_Z(g,w,i,j,k,2)*dZ_r, w(i,j,k).v_Z + vl_Z(g,w,i,j,k,3)*dZ_r};


    w_l[2] *= g.Rc(i) ;
    w_r[2] *= g.Rc(i) ;
 
    double v_l, v_r;

    v_l = w_l[1] * normR + w_l[3] * normZ;
    v_r = w_r[1] * normR + w_r[3] * normZ; 

    double rhorat = std::sqrt(w_r[0]/w_l[0]);
    double v_av = (v_l + rhorat * v_r) / (1. + rhorat);

    // Construct fluxes depending on sign of interface velocities

    fluxZ(i,j,k) = construct_fluxes(v_l, v_r, v_av, w_l, w_r);
    if(do_diffusion)
        add_diffive_fluxes(w_l, w_r, fluxZ(i,j,k), diff_fluxZ);
}


template<bool do_diffusion>
__global__ void _calc_donor_flux(GridRef g, Field3DConstRef<Prims> w, FieldConstRef<Prims> w_gas, FieldConstRef<double> cs,
                                Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ, Field3DConstRef<double> D, double gas_floor, int bound) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost+1; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost+1; j+=jstride) {
            for (int k=kidx; k<w.Nd; k+=kstride) {    
                            
                double diff_flux = 0;
                if (do_diffusion) 
                    diff_flux = compute_diff_fluxR(g, D, w, w_gas, cs, i, j, k, gas_floor, bound);
                dust_fluxR<do_diffusion>(g, w, i, j, k, fluxR, diff_flux);

                if (do_diffusion) 
                    diff_flux = compute_diff_fluxZ(g, D, w, w_gas, cs, i, j, k, gas_floor, bound);
                dust_fluxZ<do_diffusion>(g, w, i, j, k, fluxZ, diff_flux); 
            } 
        }
    }

}

template<bool do_diffusion>
__global__ void _calc_diff_flux_vl(GridRef g, Field3DConstRef<Prims> w, FieldConstRef<Prims> w_gas, FieldConstRef<double> cs,
                                    Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ, Field3DConstRef<double> D, double gas_floor, int bound) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost+1; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost+1; j+=jstride) {
            for (int k=kidx; k<w.Nd; k+=kstride) { 

                double diff_flux = 0;
                if (do_diffusion) 
                    diff_flux = compute_diff_fluxR(g, D, w, w_gas, cs, i, j, k, gas_floor, bound);
                dust_flux_vlR<do_diffusion>(g, w, i, j, k, fluxR, diff_flux);

                if (do_diffusion) 
                    diff_flux = compute_diff_fluxZ(g, D, w, w_gas, cs, i, j, k, gas_floor, bound);
                dust_flux_vlZ<do_diffusion>(g, w, i, j, k, fluxZ, diff_flux); 
            }
        }
    }

}

double calc_massw(Grid& g, Field3D<Prims>& q) {

    double mass=0;

    for (int i=g.Nghost; i<g.NR+g.Nghost; i++) {
        for (int j=g.Nghost; j<g.Nphi+g.Nghost; j++) {
            for (int k=0; k<q.Nd; k++) {
                mass += 4.*M_PI*q(i,j,k).rho * g.volume(i,j);
            }
        }
    }

    return mass;
}
double calc_massq(Grid& g, Field3D<Quants>& q) {

    double mass=0;

    for (int i=g.Nghost; i<g.NR+g.Nghost; i++) {
        for (int j=g.Nghost; j<g.Nphi+g.Nghost; j++) {
            for (int k=0; k<q.Nd; k++) {
                mass += 4.*M_PI*q(i,j,k).rho * g.volume(i,j);
            }
        }
    }

    return mass;
}

__global__ void _update_quants(GridRef g, Field3DRef<Quants> q_mids, Field3DRef<Quants> q, double dt,
                                        Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ) {
    
    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) { 
            for (int k=kidx; k<q.Nd; k+=kstride) {
                for (int l=0; l<4; l++) {
                    double df = (fluxR(i,j,k)[l] * g.area_R(i,j) - fluxR(i+1,j,k)[l] * g.area_R(i+1,j)) 
                            + (fluxZ(i,j,k)[l] * g.area_Z(i,j) - fluxZ(i,j+1,k)[l] * g.area_Z(i,j+1));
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
    
    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    int Ns = q_trac.Ns ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) { 
            for (int k=kidx; k<q.Nd; k+=kstride) {
                double df = (fluxR(i,j,k).rho * g.area_R(i,j) - fluxR(i+1,j,k).rho * g.area_R(i+1,j)) 
                            + (fluxZ(i,j,k).rho * g.area_Z(i,j) - fluxZ(i,j+1,k).rho * g.area_Z(i,j+1));
                q_mids(i,j,k).rho = q(i,j,k).rho + (dt/g.volume(i,j))*df;

                double rho_tot = q_mids(i,j,k).rho ;
                for (int s=0; s<Ns; s++) {
                    df = (fluxR_trac(i,j,s,k).rho * g.area_R(i,j) - fluxR_trac(i+1,j,s,k).rho * g.area_R(i+1,j)) 
                                + (fluxZ_trac(i,j,s,k).rho * g.area_Z(i,j) - fluxZ_trac(i,j+1,s,k).rho * g.area_Z(i,j+1));
                    q_mids_trac(i,j,s,k).rho = q_trac(i,j,s,k).rho + (dt/g.volume(i,j))*df;
                    rho_tot += q_mids_trac(i,j,s,k).rho ;
                }

                double mom_tot;
                
                for (int l=1; l<4; l++) {
                    df = (fluxR(i,j,k)[l] * g.area_R(i,j) - fluxR(i+1,j,k)[l] * g.area_R(i+1,j)) 
                            + (fluxZ(i,j,k)[l] * g.area_Z(i,j) - fluxZ(i,j+1,k)[l] * g.area_Z(i,j+1));

                    mom_tot = q(i,j,k)[l] + (dt/g.volume(i,j))*df;

                    for (int s=0; s<Ns; s++) {
                        df = (fluxR_trac(i,j,s,k)[l] * g.area_R(i,j) - fluxR_trac(i+1,j,s,k)[l] * g.area_R(i+1,j)) 
                                + (fluxZ_trac(i,j,s,k)[l] * g.area_Z(i,j) - fluxZ_trac(i,j+1,s,k)[l] * g.area_Z(i,j+1));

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

__global__ void _set_boundary_flux(GridRef g, int bound, Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            for (int k=kidx; k<fluxR.Nd; k+=kstride) {

                if (i <= g.Nghost) {
                    if (bound & BoundaryFlags::open_R_inner) {  //outflow
                        if (fluxR(i,j,k).rho > 0) // prevent inflow
                            fluxR(i,j,k) = {0.,0.,0.,0.};
                    }
                    else if (bound & BoundaryFlags::set_ext_R_inner) {} //set externally (e.g. inflow)
                    else {  //reflecting
                        fluxR(i,j,k) = {0.,0.,0.,0.};
                    }
                }

                if (j>=g.Nphi+g.Nghost) {
                    if (bound & BoundaryFlags::open_Z_outer) {
                        if (fluxZ(i,j,k).rho < 0) // prevent inflow
                            fluxZ(i,j,k) = {0.,0.,0.,0.};
                    }
                    else if (bound & BoundaryFlags::set_ext_Z_outer) {} //set externally (e.g. inflow)
                    else {
                        fluxZ(i,j,k) = {0.,0.,0.,0.};
                    }
                }        

                if (i>=g.NR+g.Nghost) {
                    if (bound & BoundaryFlags::open_R_outer) {
                        if (fluxR(i,j,k).rho < 0) // prevent inflow
                            fluxR(i,j,k) = {0.,0.,0.,0.};
                    }
                    else if (bound & BoundaryFlags::set_ext_R_outer) {} //set externally (e.g. inflow)
                    else {
                        fluxR(i,j,k) = {0.,0.,0.,0.};
                    }
                }    
                
                if (j <= g.Nghost) {
                    if (bound & BoundaryFlags::open_Z_inner) {  
                        if (fluxZ(i,j,k).rho > 0) // prevent inflow
                            fluxZ(i,j,k) = {0.,0.,0.,0.};
                    }
                    else if (bound & BoundaryFlags::set_ext_Z_inner) {} //set externally (e.g. inflow)
                    else {  
                        fluxZ(i,j,k) = {0.,0.,0.,0.};
                    }
                }    
            }
        }
    }

}

__global__ void set_flux_to_zero(GridRef g, Field3DRef<Quants> flux) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            for (int k=kidx; k<flux.Nd; k+=kstride) {
                for (int l=0; l<4; l++) {flux(i,j,k)[l] = 0.;}
            }
        }
    }

}

__global__ void _initialize_active_cells(GridRef g, Field3DConstRef<Prims> w_dust, FieldConstRef<Prims> w_gas, Field3DRef<int> active, double floor) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            for (int k=kidx; k<active.Nd; k+=kstride) {
                active(i,j,k) = w_dust(i,j,k).rho > (floor * w_gas(i,j).rho);
            }
        }
    }

}

// Specialisation for type double

__global__ void _initialize_active_cells(GridRef g, Field3DConstRef<double> w, FieldConstRef<Prims> w_gas, Field3DRef<int> active, double floor) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            for (int k=kidx; k<active.Nd; k+=kstride) {
                active(i,j,k) = w(i,j,k) > (floor * w_gas(i,j).rho);
            }
        }
    }

}

__global__
void _update_active_cells(GridRef g, Field3DRef<Prims> w_dust,
                          FieldConstRef<Prims> w_gas, Field3DRef<int> active,
                          double floor, double reactivation_factor) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            for (int k=kidx; k<active.Nd; k+=kstride) {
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

__global__ void _zero_inactive_fluxes(GridRef g, Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ, Field3DConstRef<int> active) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) { 
            for (int k=kidx; k<fluxR.Nd; k+=kstride) {
                // Don't allow mass to leave inactive cells.
                if (!active(i,j,k)) {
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

void DustDynamics::donor_cell_update(
        Grid& g, Field3DRef<Prims> w, const Field<Prims>& w_gas,
        Field3DRef<Quants> q, Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ,
        Field3DRef<int> active, dim3 blocks, dim3 threads)
{
    set_dust_boundaries(g, w, _boundary, blocks, threads);
    _calc_conserved<<<blocks,threads>>>(g, q, w);
    check_CUDA_errors("_calc_conserved") ;

    if (_DoDiffusion)
        _calc_donor_flux<true><<<blocks,threads>>>(g, w, w_gas, _cs, fluxR, fluxZ, _D, _gas_floor, _boundary);
    else
        _calc_donor_flux<false><<<blocks,threads>>>(g, w, w_gas, _cs, fluxR, fluxZ, _D, _gas_floor, _boundary);
    check_CUDA_errors("_calc_donor_flux") ;

    _set_boundary_flux<<<blocks,threads>>>(g, _boundary, fluxR, fluxZ);
    check_CUDA_errors("_set_boundary_flux") ;
    _zero_inactive_fluxes<<<blocks,threads>>>(g, fluxR, fluxZ, active);
    check_CUDA_errors("_zero_inactive_fluxes") ;
}

void DustDynamics::van_leer_update(
        Grid& g, Field3DRef<Prims> w, const Field<Prims>& w_gas,
        Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ,
        Field3DRef<int> active, dim3 blocks, dim3 threads)
{
    set_dust_boundaries(g, w, _boundary, blocks, threads);

    if (_DoDiffusion)
        _calc_diff_flux_vl<true><<<blocks,threads>>>(g, w, w_gas, _cs, fluxR, fluxZ, _D, _gas_floor, _boundary);
    else
        _calc_diff_flux_vl<false><<<blocks,threads>>>(g, w, w_gas, _cs, fluxR, fluxZ, _D, _gas_floor, _boundary);
    check_CUDA_errors("_calc_diff_flux_vl") ;

    _set_boundary_flux<<<blocks,threads>>>(g, _boundary, fluxR, fluxZ);
    check_CUDA_errors("_set_boundary_flux") ;
    _zero_inactive_fluxes<<<blocks,threads>>>(g, fluxR, fluxZ, active);
    check_CUDA_errors("_zero_inactive_fluxes") ;
}

void DustDynamics::update_quants_and_sources(Grid& g, Field3D<Prims>& w, Field3D<Quants>& q_mids, Field3D<Quants>& q, const Field<Prims>& w_gas,
                                            double dt, Field3D<Quants>& fluxR, Field3D<Quants>& fluxZ,
                                            Field3D<int>& active, dim3 blocks, dim3 threads) {

    _update_quants<<<blocks,threads>>>(g, q_mids, q, dt, fluxR, fluxZ);
    check_CUDA_errors("_update_quants") ;
    _sources.source_exp(g, w, q_mids, active, dt);
    _calc_prim<<<blocks,threads>>>(g, q_mids, w);
    check_CUDA_errors("_calc_prim") ; 
    _fix_negative_density<<<blocks,threads>>>(g, Field3DRef<Prims>(w), FieldConstRef<Prims>(w_gas), _floor);
    check_CUDA_errors("_fix_negative_density") ;
    _sources.source_imp(g, w, active, dt);

}

void DustDynamics::update_quants(Grid& g, Field3DRef<Prims> w, Field3DRef<Quants> q_mids, Field3DRef<Quants> q, const Field<Prims>& w_gas,
                                 double dt, Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ, dim3 blocks, dim3 threads) {

    _update_quants<<<blocks,threads>>>(g, q_mids, q, dt, fluxR, fluxZ);
    check_CUDA_errors("_update_quants") ;
    _calc_prim<<<blocks,threads>>>(g, q_mids, w);
    check_CUDA_errors("_calc_prim") ;
    // Used for the vapour tracers: floor at the tracer floor (as for the ice
    // and the vapour's active cells), not the dust floor, which would create
    // vapour (equal amounts of every species) wherever the vapour undershoots.
    _fix_negative_density<<<blocks,threads>>>(g, w, FieldConstRef<Prims>(w_gas), 1e-100*_floor);
    check_CUDA_errors("_fix_negative_density") ;
}


void DustDynamics::operator() (Grid& g, Field3D<Prims>& w_dust, const Field<Prims>& w_gas, double dt) {

    if (_boundary & BoundaryFlags::const_Mdot_R_inner || _boundary & BoundaryFlags::const_Mdot_R_outer) {
        throw std::runtime_error("Const Mdot BC not implemented for 2D dust, please change") ;
    } 

    if (g.Nghost < 2)
        throw std::invalid_argument("Dust dynamics requires at least 2 ghost cells") ;

    Field3D<Quants> q_mids = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, w_dust.Nd);
    Field3D<Quants> q = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, w_dust.Nd);

    Field3D<Quants> fluxR = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, w_dust.Nd);
    Field3D<Quants> fluxZ = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, w_dust.Nd);

    dim3 threads = dust_threads(q.Nd) ;
    dim3 blocks = dust_blocks(g, q.Nd, threads) ;

    if (!_active) {
        _active = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                  g.Nphi+2*g.Nghost,
                                                  w_dust.Nd);
        _initialize_active_cells<<<blocks,threads>>>(g, w_dust, w_gas, *_active, _floor);
        check_CUDA_errors("initialize_active_cells") ;
    }
    Field3D<int>& active = *_active;

    // Donor-cell stage
    donor_cell_update(g, w_dust, w_gas, q, fluxR, fluxZ, active, blocks, threads);

    // Update quantities a half time step and and source terms.
    update_quants_and_sources(g, w_dust, q_mids, q, w_gas, 0.5*dt, fluxR, fluxZ, active, blocks, threads);

    // Van Leer stage
    van_leer_update(g, w_dust, w_gas, fluxR, fluxZ, active, blocks, threads);

    // Update quantities a full time step and and source terms.
    update_quants_and_sources(g, w_dust, q_mids, q, w_gas, dt, fluxR, fluxZ, active, blocks, threads);

    constexpr double reactivation_factor = 1.1;
    _update_active_cells<<<blocks,threads>>>(g, w_dust, w_gas, active,
                                             _floor, reactivation_factor);
    check_CUDA_errors("_update_active_cells") ;
}

void DustDynamics::reinitialize_active(Grid& g, const Field3D<Prims>& w_dust,
                                       const Field<Prims>& w_gas) {
    if (!_active) {
        _active = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                  g.Nphi+2*g.Nghost,
                                                  w_dust.Nd);
    }

    dim3 threads = dust_threads(w_dust.Nd) ;
    dim3 blocks = dust_blocks(g, w_dust.Nd, threads) ;
    _initialize_active_cells<<<blocks,threads>>>(g, w_dust, w_gas, *_active, _floor);
    check_CUDA_errors("reinitialize_active") ;
}


__global__
void _compute_CFL_diff(GridRef g, Field3DConstRef<Prims> w, FieldConstRef<Prims> w_gas, FieldRef<double> CFL_grid, Field3DConstRef<double> D,
                        Field3DConstRef<int> active, double CFL_adv, double CFL_diff, bool do_diffusion) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            double CFL_k = 1e308;
            for (int k=0; k<w.Nd; k++) {

                if (!active(i,j,k)) { continue; }

                double dtR = abs(g.dRe(i)/w(i,j,k).v_R);
                double dtZ = abs(g.dZe(i,j)/w(i,j,k).v_Z);

                double CFL_RZmin = min(dtR, dtZ);
                CFL_k = min(CFL_k, CFL_adv*CFL_RZmin);

                if (do_diffusion && D(i,j,k) != 0) {
                    dtR = abs(g.dRe(i)*g.dRe(i) * w_gas(i,j).rho / D(i,j,k));
                    dtZ = abs(g.dZe(i,j)*g.dZe(i,j) * w_gas(i,j).rho / D(i,j,k));

                    CFL_RZmin = min(dtR, dtZ);
                    CFL_k = min(CFL_k, CFL_diff*CFL_RZmin);
                }
            }
            CFL_grid(i,j) = CFL_k;
        }
    } 
}

__global__
void _compute_CFL_diff(GridRef g, Field3DConstRef<Prims> w, FieldConstRef<Prims> w_gas, FieldRef<double> CFL_grid, Field3DConstRef<double> D,
                        Field3DConstRef<int> active, Field3DConstRef<int> active_vap, double CFL_adv, double CFL_diff,
                        bool do_diffusion) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            double CFL_k = 1e308;

            // Vapour (moves with the gas), if active in this cell for any
            // species. The dust limits below apply regardless.
            bool vap_active = false;
            for (int s=0; s<active_vap.Nd; s++)
                vap_active = vap_active || active_vap(i,j,s);

            if (vap_active) {
                double dtR = abs(g.dRe(i)/w_gas(i,j).v_R);
                double dtZ = abs(g.dZe(i,j)/w_gas(i,j).v_Z);

                double CFL_RZmin = min(dtR, dtZ);
                CFL_k = min(CFL_k, CFL_adv*CFL_RZmin);

                if (do_diffusion && D(i,j,0) != 0) {
                    dtR = abs(g.dRe(i)*g.dRe(i) * w_gas(i,j).rho / D(i,j,0));
                    dtZ = abs(g.dZe(i,j)*g.dZe(i,j) * w_gas(i,j).rho / D(i,j,0));

                    CFL_RZmin = min(dtR, dtZ);
                    CFL_k = min(CFL_k, CFL_diff*CFL_RZmin);
                }
            }

            for (int k=0; k<w.Nd; k++) {

                if (!active(i,j,k)) { continue; }

                double dtR = abs(g.dRe(i)/w(i,j,k).v_R);
                double dtZ = abs(g.dZe(i,j)/w(i,j,k).v_Z);

                double CFL_RZmin = min(dtR, dtZ);
                CFL_k = min(CFL_k, CFL_adv*CFL_RZmin);

                if (do_diffusion && D(i,j,k) != 0) {
                    dtR = abs(g.dRe(i)*g.dRe(i) * w_gas(i,j).rho / D(i,j,k));
                    dtZ = abs(g.dZe(i,j)*g.dZe(i,j) * w_gas(i,j).rho / D(i,j,k));

                    CFL_RZmin = min(dtR, dtZ);
                    CFL_k = min(CFL_k, CFL_diff*CFL_RZmin);
                }
            }
            CFL_grid(i,j) = CFL_k;
        }
    } 
}

double DustDynamics::get_CFL_limit(const Grid& g, const Field3D<Prims>& w, const Field<Prims>& w_gas) {

    dim3 threads(32,32) ;
    dim3 blocks((g.NR + 2*g.Nghost+31)/32,(g.Nphi + 2*g.Nghost+31)/32) ;

    Field<double> CFL_grid = create_field<double>(g);
    set_all(g, CFL_grid, std::numeric_limits<double>::max());

    if (!_active) {
        _active = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                  g.Nphi+2*g.Nghost,
                                                  w.Nd);
        dim3 active_threads = dust_threads(w.Nd) ;
        dim3 active_blocks = dust_blocks(g, w.Nd, active_threads) ;
        _initialize_active_cells<<<active_blocks,active_threads>>>(g, w, w_gas, *_active, _floor);
        check_CUDA_errors("initialize_active_cells") ;
    }

    _compute_CFL_diff<<<blocks,threads>>>(g, w, w_gas, CFL_grid, _D, *_active,
                                          _CFL_adv, _CFL_diff, _DoDiffusion);
    check_CUDA_errors("_compute_CFL_diff") ;
    Reduction::scan_R_min(g, CFL_grid);

    double dt = CFL_grid(g.NR+g.Nghost-1,g.Nghost) ;
    for (int j=g.Nghost; j < g.Nphi+g.Nghost; j++) {
        dt = std::min(dt, CFL_grid(g.NR+g.Nghost-1, j)) ;
    }

    return dt;
}

void DustDynamics::ensure_active_vap(const Grid& g, Molecules& mol, const Field<Prims>& w_gas) {

    int Ns = mol.num_species() ;
    if (_active_vap && (*_active_vap).Nd == Ns)
        return ;

    _active_vap = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                g.Nphi+2*g.Nghost,
                                                Ns);
    dim3 threads_vap = dust_threads(Ns) ;
    dim3 blocks_vap = dust_blocks(g, Ns, threads_vap) ;

    _initialize_active_cells<<<blocks_vap,threads_vap>>>(g, mol.vap, w_gas, *_active_vap, 1e-100*_floor);
    check_CUDA_errors("initialize_active_cells") ;
}

double DustDynamics::get_CFL_limit(const Grid& g, const Field3D<Prims>& w, const Field<Prims>& w_gas, Molecules& mol) {

    dim3 threads(32,32) ;
    dim3 blocks((g.NR + 2*g.Nghost+31)/32,(g.Nphi + 2*g.Nghost+31)/32) ;

    Field<double> CFL_grid = create_field<double>(g);
    set_all(g, CFL_grid, std::numeric_limits<double>::max());

    if (!_active) {
        _active = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                  g.Nphi+2*g.Nghost,
                                                  w.Nd);
        dim3 active_threads = dust_threads(w.Nd) ;
        dim3 active_blocks = dust_blocks(g, w.Nd, active_threads) ;
        _initialize_active_cells<<<active_blocks,active_threads>>>(g, w, w_gas, *_active, _floor);
        check_CUDA_errors("initialize_active_cells") ;
    }

    ensure_active_vap(g, mol, w_gas) ;

    _compute_CFL_diff<<<blocks,threads>>>(g, w, w_gas, CFL_grid, _D, 
                                            *_active, *_active_vap, _CFL_adv, _CFL_diff, _DoDiffusion);
    check_CUDA_errors("_compute_CFL_diff") ;
    Reduction::scan_R_min(g, CFL_grid);

    double dt = CFL_grid(g.NR+g.Nghost-1,g.Nghost) ;
    for (int j=g.Nghost; j < g.Nphi+g.Nghost; j++) {
        dt = std::min(dt, CFL_grid(g.NR+g.Nghost-1, j)) ;
    }

    return dt;
}

double DustDynamics::get_CFL_limit_debug(const Grid& g, const Field3D<Prims>& w, const Field<Prims>& w_gas) {

    dim3 threads(32,32) ;
    dim3 blocks((g.NR + 2*g.Nghost+31)/32,(g.Nphi + 2*g.Nghost+31)/32) ;

    Field<double> CFL_grid = create_field<double>(g);
    set_all(g, CFL_grid, std::numeric_limits<double>::max());

    if (!_active) {
        _active = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                  g.Nphi+2*g.Nghost,
                                                  w.Nd);
        dim3 active_threads = dust_threads(w.Nd) ;
        dim3 active_blocks = dust_blocks(g, w.Nd, active_threads) ;
        _initialize_active_cells<<<active_blocks,active_threads>>>(g, w, w_gas, *_active, _floor);
        check_CUDA_errors("initialize_active_cells") ;
    }

    _compute_CFL_diff<<<blocks,threads>>>(g, w, w_gas, CFL_grid, _D, *_active,
                                          _CFL_adv, _CFL_diff, _DoDiffusion);
    check_CUDA_errors("_compute_CFL_diff") ;

    double dt = std::numeric_limits<double>::max() ;
    int iind,jind;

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

__device__ __host__ inline
bool _is_gas_floored(const Prims& w_g, double gas_floor) {
    return w_g.rho <= gas_floor ;
}

// Mark the height of cells where the gas has hit the floor (else a large sentinel),
// so that an inclusive min-scan over Z gives the lowest such height per radius.
__global__ void _mark_gas_floor_height(GridRef g, FieldRef<Prims> w_g, double gas_floor, FieldRef<double> height) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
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

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ; 
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {   
            for (int k=kidx; k<w.Nd; k+=kstride) {
                if (g.Zc(i,j) > h[i] || h[i] == g.Zc(i,g.Nghost)) {
                    active(i,j,k) = 0;
                    w(i,j,k).rho = _floor*w_g(i,j).rho ;
                    w(i,j,k).v_R = 0.;
                    w(i,j,k).v_phi = w_g(i,j).v_phi;
                    w(i,j,k).v_Z = 0.;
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

    dim3 threads = dust_threads(w_dust.Nd) ;
    dim3 blocks = dust_blocks(g, w_dust.Nd, threads) ;

    if (!_active) {
        _active = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                  g.Nphi+2*g.Nghost,
                                                  w_dust.Nd);

        _initialize_active_cells<<<blocks,threads>>>(g, w_dust, w_gas, *_active, _floor);
        check_CUDA_errors("initialize_active_cells") ;
    }
    Field3D<int>& active = *_active;

    _floor_above<<<blocks,threads>>>(g, w_dust, w_gas, h.get(), active,_floor);
}

__global__ 
void _enforce_floor_for_inactive(GridRef g, Field3DRef<Prims> w, FieldConstRef<Prims> w_gas, Field3DConstRef<int> active, double _floor) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ; 
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {   
            for (int k=kidx; k<w.Nd; k+=kstride) {
                if (!active(i,j,k)) {
                    w(i,j,k).rho = _floor*w_gas(i,j).rho ;
                    w(i,j,k).v_R = 0.;
                    w(i,j,k).v_phi = w_gas(i,j).v_phi;
                    w(i,j,k).v_Z = 0.;
                }
            } 
        }
    }
}

void DustDynamics::enforce_floor_for_inactive(Grid& g, Field3D<Prims>& w_dust, const Field<Prims>& w_gas) const {

    dim3 threads = dust_threads(w_dust.Nd) ;
    dim3 blocks = dust_blocks(g, w_dust.Nd, threads) ;

    if (!_active) {
        _active = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                  g.Nphi+2*g.Nghost,
                                                  w_dust.Nd);

        _initialize_active_cells<<<blocks,threads>>>(g, w_dust, w_gas, *_active, _floor);
        check_CUDA_errors("initialize_active_cells") ;
    }
    Field3D<int>& active = *_active;

    _enforce_floor_for_inactive<<<blocks,threads>>>(g, w_dust, w_gas, active, _floor);
    check_CUDA_errors("_enforce_floor_for_inactive") ;
}

// Ice-vapour dynamics
//
// The ice of each species is advected as a tracer of the dust: w_trac and
// the tracer quantities are Field4Ds holding the dust's size bins for each
// species. The fluxes are computed for each species on a view of that
// species (so that the dust's D and active cells are used for each size), and
// _update_quants shares the momentum of each dust size between the dust and
// all of its ice. The vapours move with the gas.

// View of entry s of each cell of f (e.g. one vapour species)
template<typename T>
static Field3DRef<T> entry(Field3D<T>& f, int s) {
    return Field3DRef<T>(Field3DRef<T>(f), s, 1) ;
}

__global__ void _init_tracer_prims(GridRef g, Field3DRef<Prims> w, FieldConstRef<Prims> wg, Field4DRef<Prims> w_trac, Field3DRef<Prims> w_trac_vap, MoleculesRef mol) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {

            // The vapours, once per cell
            if (kidx == 0) {
                for (int s=0; s<mol.Ns; s++) {
                    w_trac_vap(i,j,s).rho = mol.vap(i,j,s);

                    for (int l=1; l<4; l++) {
                        w_trac_vap(i,j,s)[l] = wg(i,j)[l];
                    }
                }
            }

            for (int k=kidx; k<w.Nd; k+=kstride) {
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

__global__ void _update_tracers(GridRef g, Field3DRef<Prims> w_trac, Field3DRef<double> tracers) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int k=kidx; k<w_trac.Nd; k+=kstride) {

                tracers(i,j,k) = w_trac(i,j,k).rho;

            }
        }
    }

}

__global__ void _update_tracers(GridRef g, Field3DRef<Quants> w_trac, FieldConstRef<Prims> w_gas, Field3DRef<double> tracers, double floor) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int k=kidx; k<w_trac.Nd; k+=kstride) {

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

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int s=0; s<mol.Ns; s++) {
                mol.vap(i,j,s) = w_trac(i,j,s).rho;
            }
        }
    }

}

__global__ void _copy_dust_vels(GridRef g, Field3DRef<Prims> wd, Field4DRef<Prims> wtrac, Field4DRef<Quants> qtrac) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ; 
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {   
            for (int k=kidx; k<wd.Nd; k+=kstride) {
                for (int s=0; s<wtrac.Ns; s++) {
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

    Field3D<Quants> q_mids = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, Nd);
    Field3D<Quants> q = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, Nd);
    Field4D<Quants> q_mids_trac = create_field4D<Quants>(g, Ns, Nd);
    Field4D<Quants> q_trac = create_field4D<Quants>(g, Ns, Nd);

    Field3D<Quants> fluxR = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, Nd);
    Field3D<Quants> fluxZ = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, Nd);
    Field4D<Quants> fluxR_trac = create_field4D<Quants>(g, Ns, Nd);
    Field4D<Quants> fluxZ_trac = create_field4D<Quants>(g, Ns, Nd);

    dim3 threads = dust_threads(Nd) ;
    dim3 blocks = dust_blocks(g, Nd, threads) ;

    // All the tracers at once
    dim3 threads_trac = dust_threads(Ns*Nd) ;
    dim3 blocks_trac = dust_blocks(g, Ns*Nd, threads_trac) ;

    dim3 threads2D(32,32,1) ;
    dim3 blocks2D((g.NR + 2*g.Nghost+31)/32,(g.Nphi + 2*g.Nghost+31)/32,1) ;

    // One vapour species, or all of them
    dim3 threads_vap = dust_threads(1) ;
    dim3 blocks_vap = dust_blocks(g, 1, threads_vap) ;
    dim3 threads_vaps = dust_threads(Ns) ;
    dim3 blocks_vaps = dust_blocks(g, Ns, threads_vaps) ;

    // Initialise tracers

    Field4D<Prims> w_trac = create_field4D<Prims>(g, Ns, Nd);
    Field3D<Prims> w_trac_vap = create_field3D<Prims>(g, Ns);
    _init_tracer_prims<<<blocks,threads>>>(g, w_dust, w_gas, w_trac, w_trac_vap, mol);
    check_CUDA_errors("_init_tracer_prims") ;

    if (!_active) {
        _active = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                  g.Nphi+2*g.Nghost,
                                                  Nd);
        _initialize_active_cells<<<blocks,threads>>>(g, w_dust, w_gas, *_active, _floor);
        check_CUDA_errors("initialize_active_cells") ;
    }
    Field3D<int>& active = *_active;

    // Donor-cell stage for dust and tracers

    donor_cell_update(g, w_dust, w_gas, q, fluxR, fluxZ, active, blocks, threads);
    for (int s=0; s<Ns; s++)
        donor_cell_update(g, w_trac.species(s), w_gas, q_trac.species(s), fluxR_trac.species(s), fluxZ_trac.species(s), active, blocks, threads);

    // Update quantities a half time step and and source terms.

    _update_quants<<<blocks,threads>>>(g, q_mids, q, q_mids_trac, q_trac, dt/2., fluxR, fluxZ, fluxR_trac, fluxZ_trac);
    check_CUDA_errors("_update_quants") ;

    // Update sources

    _sources.source_exp(g, w_dust, q_mids, active, dt/2.);
    _calc_prim<<<blocks,threads>>>(g, q_mids, w_dust);
    check_CUDA_errors("_calc_prim") ; 
    _fix_negative_density<<<blocks,threads>>>(g, Field3DRef<Prims>(w_dust), FieldConstRef<Prims>(w_gas), _floor);
    check_CUDA_errors("_fix_negative_density") ;
    _fix_negative_density<<<blocks_trac,threads_trac>>>(g, Field3DRef<Quants>(q_mids_trac.flat()), FieldConstRef<Prims>(w_gas), 1e-100*_floor);
    check_CUDA_errors("_fix_negative_density") ;

    // Update sizegrid for half-time densities (after flooring), before the
    // implicit drag needs t_stop

    sizes.update_sizes(w_gas, w_dust, q_mids_trac.flat());

    _sources.source_imp(g, w_dust, active, dt/2.);
    
    set_dust_boundaries(g, w_dust, _boundary, blocks, threads);

    // Copy dust velocities to tracers
    _copy_dust_vels<<<blocks,threads>>>(g, w_dust, w_trac, q_mids_trac);
    check_CUDA_errors("_copy_dust_vels") ; 

    _fix_negative_density<<<blocks_trac,threads_trac>>>(g, Field3DRef<Prims>(w_trac.flat()), FieldConstRef<Prims>(w_gas), 1e-100*_floor);
    check_CUDA_errors("_fix_negative_density") ;

    // Van Leer stage for dust and tracers

    van_leer_update(g, w_dust, w_gas, fluxR, fluxZ, active, blocks, threads);
    for (int s=0; s<Ns; s++)
        van_leer_update(g, w_trac.species(s), w_gas, fluxR_trac.species(s), fluxZ_trac.species(s), active, blocks, threads);

    // Update tracer quantities a full time step

    _update_quants<<<blocks,threads>>>(g, q_mids, q, q_mids_trac, q_trac, dt, fluxR, fluxZ, fluxR_trac, fluxZ_trac);
    check_CUDA_errors("_update_quants") ;

    // Update sources

    _sources.source_exp(g, w_dust, q_mids, active, dt);
    _calc_prim<<<blocks, threads>>>(g, q_mids, w_dust);
    check_CUDA_errors("_calc_prim") ; 
    _fix_negative_density<<<blocks,threads>>>(g, Field3DRef<Prims>(w_dust), FieldConstRef<Prims>(w_gas), _floor);
    check_CUDA_errors("_fix_negative_density") ;
    _fix_negative_density<<<blocks_trac,threads_trac>>>(g, Field3DRef<Quants>(q_mids_trac.flat()), FieldConstRef<Prims>(w_gas), 1e-100*_floor);
    check_CUDA_errors("_fix_negative_density") ;

    // Update sizegrid for full-time densities (after flooring), before the
    // implicit drag needs t_stop

    sizes.update_sizes(w_gas, w_dust, q_mids_trac.flat());

    _sources.source_imp(g, w_dust, active, dt);

    // Update tracers

    _update_tracers<<<blocks_trac,threads_trac>>>(g, q_mids_trac.flat(), w_gas, mol.ice.flat(), 1e-100*_floor);
    check_CUDA_errors("_update_tracers") ;

    constexpr double reactivation_factor = 1.1;
    _update_active_cells<<<blocks,threads>>>(g, w_dust, w_gas, active,
                                             _floor, reactivation_factor);
    check_CUDA_errors("_update_active_cells") ;

    // Vapour update, one species at a time

    Field3D<Quants> q_mids_vap = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, Ns);
    Field3D<Quants> q_vap = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, Ns);

    Field3D<Quants> fluxZ_vap = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, Ns);
    Field3D<Quants> fluxR_vap = Field3D<Quants>(g.NR+2*g.Nghost, g.Nphi+2*g.Nghost, Ns);

    ensure_active_vap(g, mol, w_gas) ;
    Field3D<int>& active_vap = *_active_vap;

    for (int s=0; s<Ns; s++) {
        Field3DRef<Prims> w_s = entry(w_trac_vap, s) ;

        donor_cell_update(g, w_s, w_gas, entry(q_vap, s), entry(fluxR_vap, s), entry(fluxZ_vap, s), entry(active_vap, s), blocks_vap, threads_vap);

        update_quants(g, w_s, entry(q_mids_vap, s), entry(q_vap, s), w_gas, 0.5*dt, entry(fluxR_vap, s), entry(fluxZ_vap, s), blocks_vap, threads_vap);

        van_leer_update(g, w_s, w_gas, entry(fluxR_vap, s), entry(fluxZ_vap, s), entry(active_vap, s), blocks_vap, threads_vap);

        update_quants(g, w_s, entry(q_mids_vap, s), entry(q_vap, s), w_gas, dt, entry(fluxR_vap, s), entry(fluxZ_vap, s), blocks_vap, threads_vap);
    }

    _update_tracer_vap<<<blocks2D, threads2D>>>(g, w_trac_vap, mol);
    check_CUDA_errors("_update_tracer_vap") ;

    _update_active_cells<<<blocks_vaps,threads_vaps>>>(g, w_trac_vap, w_gas, active_vap,
                                             1e-100*_floor, reactivation_factor);
    check_CUDA_errors("_update_active_cells") ;
}
