#include <iostream>
#include "cuda_runtime.h"

#include "grid.h"
#include "dustdynamics.h"
#include "dustdynamics1D.h"
#include "icevapour.h"
#include "constants.h"
#include "van_leer.h"
#include "drag_const.h"

template<bool full_stokes>
__global__
void _calc_dust_vel(GridRef g, Field3DRef<Prims1D> W_d, FieldRef<Prims1D> W_g, FieldConstRef<double> cs, double GMstar, Field3DRef<Grain> grain_props, Field3DRef<double> D, double mu, double alpha, double /*floor*/) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int kidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int istride = gridDim.x * blockDim.x ;
    int kstride = gridDim.z * blockDim.z ;

    int j = g.Nghost;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int k=kidx; k<W_d.Nd; k+=kstride) {

            double Om = sqrt(GMstar/g.Rc(i))/g.Rc(i);
            double St = calc_t_s<full_stokes>(W_d(i,j,k), W_g(i,j), grain_props(i,j,k).a, grain_props(i,j,k).rho, cs(i,j), mu, Om) * Om;

            double _alpha = D(i,j,k) * Om / (cs(i,j)*cs(i,j) * W_g(i,j).Sig);
            
            W_d(i,j,k).v_R = (W_g(i,j).v_R + 2.*(W_g(i,j).v_phi-Om*g.Rc(i))*St)/(1.+St*St);
            W_d(i,j,k).v_phi = Om*g.Rc(i) + 0.5*(-W_g(i,j).v_R*St + 2.*(W_g(i,j).v_phi-Om*g.Rc(i)))/(1.+St*St);
            W_d(i,j,k).v_Z = St * cs(i,j) * sqrt(1./(1.+St/_alpha));
        }
    }

}

template<bool full_stokes>
__global__
void _calc_dust_vel(GridRef g, GridRef g2D, Field3DRef<Prims1D> W_d, FieldRef<Prims1D> W_g, FieldRef<Prims> W_g2D, FieldConstRef<double> cs, double GMstar, RealType rho_m, Field3DRef<Grain> grain_props, Field3DRef<double> D, double mu, double alpha, double /*floor*/) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int kidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int istride = gridDim.x * blockDim.x ;
    int kstride = gridDim.z * blockDim.z ;

    int j = g.Nghost;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int k=kidx; k<W_d.Nd; k+=kstride) {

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
                        FieldConstRef<double>& cs, Star& star, SizeGrid& sizes, Field3DRef<double>& D, double mu, double alpha, double floor) {

    dim3 threads2D(32,1,16) ;
    dim3 blocks2D((g.NR + 2*g.Nghost+31)/32,1,(W_d.Nd+15)/16) ;

    _calc_dust_vel<full_stokes><<<blocks2D, threads2D>>>(g, W_d, W_g, cs, star.GM, sizes.grain_props, D, mu, alpha, floor);
    check_CUDA_errors("_calc_dust_vel");

}

template<bool full_stokes>
void calculate_dust_vel(Grid& g, Grid& g2D, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, Field<Prims>& W_g2D,
                        FieldConstRef<double>& cs, Star& star, SizeGrid& sizes, Field3DRef<double>& D, double mu, double alpha, double floor) {

    dim3 threads2D(32,1,16) ;
    dim3 blocks2D((g.NR + 2*g.Nghost+31)/32,1,(W_d.Nd+15)/16) ;

    _calc_dust_vel<full_stokes><<<blocks2D, threads2D>>>(g, g2D, W_d, W_g, W_g2D, cs, star.GM, sizes.solid_density(), sizes.grain_props, D, mu, alpha, floor);
    check_CUDA_errors("_calc_dust_vel");

}

__device__
double vl(GridRef& g, Field3DConstRef<Prims1D>& Qty, int i, int k, int qidx) {
    return vl_R(g, Qty, i, g.Nghost, k, qidx) ;
}

__device__
double compute_diff_flux(GridRef& g, Field3DConstRef<Prims1D>& W_d, FieldConstRef<Prims1D> W_g, Field3DRef<double>& D, int i, int k, double gas_floor, int bound) {

    if ((i < g.Nghost+1 && !(bound & BoundaryFlags::set_ext_R_inner)) || (i > g.NR+g.Nghost-1 && !(bound & BoundaryFlags::set_ext_R_outer))) { return 0.; }
    else if (W_g(i,g.Nghost).Sig < 1.1*gas_floor) {
        return 0 ;
    }

    double dRc = g.dRc(i-1);
    double dRe = g.Re(i)-g.Rc(i-1);

    double D_e = D(i-1,g.Nghost,k) + dRe*(D(i,g.Nghost,k)-D(i-1,g.Nghost,k)) / dRc;
    double ddtg = (W_d(i,g.Nghost,k).Sig/W_g(i,g.Nghost).Sig - W_d(i-1,g.Nghost,k).Sig/W_g(i-1,g.Nghost).Sig) / dRc;

    double flux = - D_e * ddtg;

    return flux;
}

__device__
void construct_diff_fluxes(GridRef& g, double v_l, double v_r, double v_av, 
                  double sig_l, double sig_r, Field3DRef<double>& flux, double diff_flux, int i, int k) {

    if (v_l < 0 && v_r > 0) {
        flux(i,g.Nghost,k) = diff_flux; 
    }
    
    if (v_av > 0.) {  
        flux(i,g.Nghost,k) = sig_l*v_l + diff_flux;
    }

    if (v_av < 0.) {   
        flux(i,g.Nghost,k) = sig_r*v_r + diff_flux;
    }

    if (v_av == 0.) {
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

__global__ void _calc_diff_flux(GridRef g, Field3DConstRef<Prims1D> W_d, FieldConstRef<Prims1D> W_g,
                         Field3DRef<double> flux, Field3DRef<double> D, double gas_floor, int bound) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int kidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int istride = gridDim.x * blockDim.x ;
    int kstride = gridDim.z * blockDim.z ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost+1; i+=istride) {
        for (int k=kidx; k<W_d.Nd; k+=kstride) {

            double diff_flux = compute_diff_flux(g, W_d, W_g, D, i, k, gas_floor, bound);

            dust_diff_flux(g, W_d, i, k, flux, diff_flux);

        }
    }
}

__global__ void _calc_diff_flux_vl(GridRef g, Field3DConstRef<Prims1D> W_d, FieldConstRef<Prims1D> W_g, 
                                    Field3DRef<double> flux, Field3DRef<double> D, double gas_floor, int bound) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int kidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int istride = gridDim.x * blockDim.x ;
    int kstride = gridDim.z * blockDim.z ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost+1; i+=istride) {
        for (int k=kidx; k<W_d.Nd; k+=kstride) {

            double diff_flux = compute_diff_flux(g, W_d, W_g, D, i, k, gas_floor, bound);

            dust_diff_flux_vl(g, W_d, i, k, flux, diff_flux);

        }
    }
}

__global__
void _set_bounds_d(GridRef g, Field3DRef<Prims1D> W_d, int bound, double /*floor*/) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int kidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int istride = gridDim.x * blockDim.x ;
    int kstride = gridDim.z * blockDim.z ;

    int j = g.Nghost;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int k=kidx; k<W_d.Nd; k+=kstride) {

            if (i < g.Nghost) {
                if (bound & BoundaryFlags::open_R_inner) {  //outflow
                    if (W_d(g.Nghost,j,k).v_R < 0.) {
                        W_d(i,j,k) = W_d(g.Nghost,j,k) ;
                    }
                    else {
                        W_d(i,j,k) = W_d(2*g.Nghost-1-i,j,k) ;
                        W_d(i,j,k).v_R *= -1 ;
                    }
                }
                else if (bound & BoundaryFlags::set_ext_R_inner) {} //set externally (e.g. inflow)
                else {  //reflecting
                    W_d(i,j,k) = W_d(2*g.Nghost-1-i,j,k) ;
                    W_d(i,j,k).v_R *= -1 ;
                }
            }        

            if (i>=g.NR+g.Nghost) {
                if (bound & BoundaryFlags::open_R_outer) {
                    if (W_d(g.NR+g.Nghost-1,j,k).v_R > 0.) {
                        W_d(i,j,k) = W_d(g.NR+g.Nghost-1,j,k);
                    }
                    else {
                        W_d(i,j,k) = W_d(g.NR+g.Nghost-1,j,k);
                        W_d(i,j,k).v_R *= -1 ;
                    }
                }
                else if (bound & BoundaryFlags::set_ext_R_outer) {} //set externally (e.g. inflow)
                else {
                    W_d(i,j,k) = W_d(g.NR+g.Nghost-1,j,k);
                    W_d(i,j,k).v_R *= -1 ;
                }
            }    
        
        }
    }
}


__global__ void _set_boundary_flux(GridRef g, int bound, Field3DRef<double> flux) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int kidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int istride = gridDim.x * blockDim.x ;
    int kstride = gridDim.z * blockDim.z ;

    int j = g.Nghost;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int k=kidx; k<flux.Nd; k+=kstride) {

            if (i <= g.Nghost) {
                if (bound & BoundaryFlags::open_R_inner) {  //outflow
                    if (flux(i,j,k) > 0) // prevent inflow
                        flux(i,j,k) = 0.;
                }
                else if (bound & BoundaryFlags::set_ext_R_inner) {} //set externally (e.g. inflow)
                else {  //reflecting
                    flux(i,j,k) = 0.;
                }
            }     

            if (i>=g.NR+g.Nghost) {
                if (bound & BoundaryFlags::open_R_outer) {
                    if (flux(i,j,k) < 0) // prevent inflow
                        flux(i,j,k) = 0.;
                }
                else if (bound & BoundaryFlags::set_ext_R_outer) {} //set externally (e.g. inflow)
                else {
                    flux(i,j,k) = 0.;
                }
            }    
        }
    }
}

__global__ void _update_mid_Sig(GridRef g, Field3DRef<Prims1D> W_d_mid, Field3DRef<Prims1D> W_d, FieldConstRef<Prims1D> W_g, double dt, Field3DRef<double> flux, double floor) {
    
    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int kidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int istride = gridDim.x * blockDim.x ;
    int kstride = gridDim.z * blockDim.z ;

    int j = g.Nghost;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int k=kidx; k<W_d.Nd; k+=kstride) {

            double dRf = g.Re(i) * flux(i,j,k) - g.Re(i+1) * flux(i+1,j,k);
            double dV = 0.5 * (g.Re(i+1)*g.Re(i+1) - g.Re(i)*g.Re(i));

            W_d_mid(i,j,k).Sig = W_d(i,j,k).Sig + (0.5*dt/dV)*dRf;

            if (W_d_mid(i,j,k).Sig < 1.1*floor*W_g(i,g.Nghost).Sig) { W_d(i,j,k).Sig = floor*W_g(i,g.Nghost).Sig; } 

        }
    }

}

__global__ void _update_Sig(GridRef g, Field3DRef<Prims1D> W_d, FieldConstRef<Prims1D> W_g, double dt, Field3DRef<double> flux, double floor) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int kidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int istride = gridDim.x * blockDim.x ;
    int kstride = gridDim.z * blockDim.z ;

    int j = g.Nghost;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int k=kidx; k<W_d.Nd; k+=kstride) {

            double dRf = g.Re(i) * flux(i,j,k) - g.Re(i+1) * flux(i+1,j,k);
            double dV = 0.5 * (g.Re(i+1)*g.Re(i+1) - g.Re(i)*g.Re(i));

            W_d(i,j,k).Sig = W_d(i,j,k).Sig + (dt/dV)*dRf;
            
            if (W_d(i,j,k).Sig < 1.1*floor*W_g(i,g.Nghost).Sig) { W_d(i,j,k).Sig = floor*W_g(i,g.Nghost).Sig; } 

        }
    }
}

__global__ void copy_boundaries(GridRef g, Field3DRef<Prims1D> W_d, Field3DRef<Prims1D> W_d_mid, int bound) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int kidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int istride = gridDim.x * blockDim.x ;
    int kstride = gridDim.z * blockDim.z ;

    int j = g.Nghost;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int k=kidx; k<W_d.Nd; k+=kstride) {
            if (i < g.Nghost) {
                if (bound & BoundaryFlags::set_ext_R_inner) {
                    W_d_mid(i,j,k) = W_d(i,j,k);
                }
            }     

            if (i >= g.NR+g.Nghost) {
                if (bound & BoundaryFlags::set_ext_R_outer) {
                    W_d_mid(i,j,k) = W_d(i,j,k);
                }
            }    
        }
    }
}

template<bool use_full_stokes>
void DustDyn1D<use_full_stokes>::operator() (Grid& g, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, double dt) {

    dim3 threads(32,1,16) ;
    dim3 blocks((g.NR + 2*g.Nghost+31)/32,1,(W_d.Nd+31)/32) ;

    // calculate advection-diffusion

    Field3D<Prims1D> W_d_mid = Field3D<Prims1D>(g.NR+2*g.Nghost,1+2*g.Nghost,W_d.Nd);

    if (_boundary & BoundaryFlags::const_Mdot_R_inner || _boundary & BoundaryFlags::const_Mdot_R_outer) {
        throw std::runtime_error("Const Mdot BC not implemented for 1D dust, please change") ;
    } 

    if (_boundary & BoundaryFlags::set_ext_R_inner || _boundary & BoundaryFlags::set_ext_R_outer) {
        copy_boundaries<<<blocks,threads>>>(g, W_d, W_d_mid, _boundary);
    }

    Field3D<double> flux = Field3D<double>(g.NR+2*g.Nghost,1+2*g.Nghost,W_d.Nd);

    _set_bounds_d<<<blocks,threads>>>(g, W_d, _boundary, _floor);
    check_CUDA_errors("_set_bounds_d");

    // Calc donor cell flux

    _calc_diff_flux<<<blocks,threads>>>(g, W_d, W_g, flux, _D, _gas_floor, _boundary);
    check_CUDA_errors("_set_bounds_d");

    // Update quantities a half time step
    _set_boundary_flux<<<blocks,threads>>>(g, _boundary, flux);
    check_CUDA_errors("_set_boundary_flux");
    _update_mid_Sig<<<blocks,threads>>>(g, W_d_mid, W_d, W_g, dt, flux, _floor);
    check_CUDA_errors("_update_mid_Sig");
    (void) cudaDeviceSynchronize();
    if (use_full_stokes) {
        calculate_dust_vel<true>(g, W_d_mid, W_g, _cs, _star, _sizes, _D, _mu, _alpha, _floor);
    }
    else {
        calculate_dust_vel<false>(g, W_d_mid, W_g, _cs, _star, _sizes, _D, _mu, _alpha, _floor);
    }

    _set_bounds_d<<<blocks,threads>>>(g, W_d_mid, _boundary, _floor);
    check_CUDA_errors("_set_bounds_d");

    // Compute fluxes with Van Leer

    _calc_diff_flux_vl<<<blocks,threads>>>(g, W_d_mid, W_g, flux, _D, _gas_floor, _boundary);
    check_CUDA_errors("_calc_diff_flux_vl");

    _set_boundary_flux<<<blocks,threads>>>(g, _boundary, flux);
    check_CUDA_errors("_set_boundary_flux");
    _update_Sig<<<blocks,threads>>>(g, W_d, W_g, dt, flux, _floor);
    check_CUDA_errors("_update_Sig");
    (void) cudaDeviceSynchronize();
    if (use_full_stokes) {
        calculate_dust_vel<true>(g, W_d, W_g, _cs, _star, _sizes, _D, _mu, _alpha, _floor);
    }
    else {
        calculate_dust_vel<false>(g, W_d, W_g, _cs, _star, _sizes, _D, _mu, _alpha, _floor);
    }
}

// Ice-vapour dynamics. The ice of each species is a tracer of the dust
// (a Field4D with the dust's size bins for each species), the vapours
// diffuse with the gas. Kernels that do not depend on the size bin run on all
// species at once (flat()); the diffusive fluxes, which use D for each size,
// run on one species at a time.

__global__ void _init_tracer_prims(GridRef g, Field3DRef<Prims1D> w, FieldConstRef<Prims1D> wg, Field4DRef<Prims1D> w_trac, Field3DRef<Prims1D> w_trac_vap, Field3DRef<Prims1D> w_trac_vap_mid, MoleculesRef mol) {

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
                    w_trac_vap(i,j,s)[0] = mol.vap(i,j,s);
                    w_trac_vap_mid(i,j,s)[0] = mol.vap(i,j,s);

                    for (int l=1; l<4; l++) {
                        w_trac_vap(i,j,s)[l] = wg(i,j)[l];
                        w_trac_vap_mid(i,j,s)[l] = wg(i,j)[l];
                    }
                }
            }

            for (int k=kidx; k<w.Nd; k+=kstride) {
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

__global__ void _update_tracers(GridRef g, Field3DRef<Prims1D> w_trac, FieldConstRef<Prims1D> w_gas, Field3DRef<double> tracers, double floor) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.z * blockDim.z ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int k=kidx; k<w_trac.Nd; k+=kstride) {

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

__global__ void _update_tracer_vap(GridRef g, Field3DRef<Prims1D> w_trac, FieldConstRef<Prims1D> w_gas, MoleculesRef mol, double floor) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            for (int s=0; s<mol.Ns; s++) {
                double f = w_trac(i,j,s)[0] / (floor * w_gas(i,j)[0]) ;
                if (f < 1.1) {
                    mol.vap(i,j,s) = w_gas(i,j)[0] * floor;
                }          
                else{
                    mol.vap(i,j,s) = w_trac(i,j,s)[0];
                } 
            }
        }
    }

}

__global__ void _copy_dust_vels(GridRef g, Field3DRef<Prims1D> wd, Field4DRef<Prims1D> wtrac) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ; 
    int kstride = gridDim.z * blockDim.z ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {   
            for (int k=kidx; k<wd.Nd; k+=kstride) {
                for (int s=0; s<wtrac.Ns; s++) {
                    for (int l=1; l<4; l++) {
                        wtrac(i,j,s,k)[l] = wd(i,j,k)[l];
                    }
                }
            }
        }
    }
}

// View of entry s of each cell of f (one vapour species)
template<typename T>
static Field3DRef<T> entry(Field3D<T>& f, int s) {
    return Field3DRef<T>(Field3DRef<T>(f), s, 1) ;
}

template<bool use_full_stokes>
void DustDyn1D<use_full_stokes>::operator() (Grid& g, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, Molecules& mol, Field3D<double>& D_vap, double dt, SizeGrid& sizes) {

    if (mol.num_dust() != W_d.Nd)
        throw std::invalid_argument("DustDyn1D: the molecules must have the number of grain sizes of the dust") ;

    int Nd = W_d.Nd, Ns = mol.num_species() ;
    int NR = g.NR+2*g.Nghost, NZ = 1+2*g.Nghost ;

    dim3 threads(32,1,16) ;
    dim3 blocks((NR+31)/32,1,(Nd+15)/16) ;
    // All the tracers at once
    dim3 blocks_trac((NR+31)/32,1,(Ns*Nd+15)/16) ;

    // calculate advection-diffusion

    Field3D<Prims1D> W_d_mid = Field3D<Prims1D>(NR,NZ,Nd);
    Field4D<Prims1D> W_trac_mid = Field4D<Prims1D>(NR,NZ,Ns,Nd);

    Field4D<Prims1D> W_trac = create_field4D<Prims1D>(g, Ns, Nd);
    Field3D<Prims1D> W_trac_vap = create_field3D<Prims1D>(g, Ns);
    Field3D<Prims1D> W_trac_vap_mid = create_field3D<Prims1D>(g, Ns);
    // Species (contiguous in memory) on x
    dim3 threads_init(32,1,8) ;
    dim3 blocks_init((Nd+31)/32, g.Nphi + 2*g.Nghost, (NR+7)/8) ;
    _init_tracer_prims<<<blocks_init,threads_init>>>(g, W_d, W_g, W_trac, W_trac_vap, W_trac_vap_mid, mol);

    if (_boundary & BoundaryFlags::set_ext_R_inner || _boundary & BoundaryFlags::set_ext_R_outer) {
        copy_boundaries<<<blocks,threads>>>(g, W_d, W_d_mid, _boundary);
        copy_boundaries<<<blocks_trac,threads>>>(g, W_trac.flat(), W_trac_mid.flat(), _boundary);
    }

    Field3D<double> flux = Field3D<double>(NR,NZ,Nd);
    Field4D<double> flux_trac = Field4D<double>(NR,NZ,Ns,Nd);
    Field3D<double> flux_tracvap = Field3D<double>(NR,NZ,Ns);

    _set_bounds_d<<<blocks,threads>>>(g, W_d, _boundary, _floor);
    _set_bounds_d<<<blocks_trac,threads>>>(g, W_trac.flat(), _boundary, 1e-100*_floor);
    check_CUDA_errors("_set_bounds_d");

    // Calc donor cell flux

    _calc_diff_flux<<<blocks,threads>>>(g, W_d, W_g, flux, _D, _gas_floor, _boundary);
    for (int s=0; s<Ns; s++)
        _calc_diff_flux<<<blocks,threads>>>(g, W_trac.species(s), W_g, flux_trac.species(s), _D, _gas_floor, _boundary);

    // Update quantities a half time step
    _set_boundary_flux<<<blocks,threads>>>(g, _boundary, flux);
    _set_boundary_flux<<<blocks_trac,threads>>>(g, _boundary, flux_trac.flat());
    check_CUDA_errors("_set_boundary_flux");
    _update_mid_Sig<<<blocks,threads>>>(g, W_d_mid, W_d, W_g, dt, flux, _floor);
    _update_mid_Sig<<<blocks_trac,threads>>>(g, W_trac_mid.flat(), W_trac.flat(), W_g, dt, flux_trac.flat(), 1e-100*_floor);
    check_CUDA_errors("_update_mid_Sig");
    cudaDeviceSynchronize();

    sizes.update_sizes(W_g, W_d_mid, W_trac_mid);

    if (use_full_stokes) {
        calculate_dust_vel<true>(g, W_d_mid, W_g, _cs, _star, sizes, _D, _mu, _alpha, _floor);
    }
    else {
        calculate_dust_vel<false>(g, W_d_mid, W_g, _cs, _star, sizes, _D, _mu, _alpha, _floor);
    }

    _copy_dust_vels<<<blocks,threads>>>(g, W_d_mid, W_trac_mid);
    _set_bounds_d<<<blocks,threads>>>(g, W_d_mid, _boundary, _floor);
    _set_bounds_d<<<blocks_trac,threads>>>(g, W_trac_mid.flat(), _boundary, 1e-100*_floor);
    check_CUDA_errors("_set_bounds_d");

    // Compute fluxes with Van Leer

    _calc_diff_flux_vl<<<blocks,threads>>>(g, W_d_mid, W_g, flux, _D, _gas_floor, _boundary);
    for (int s=0; s<Ns; s++)
        _calc_diff_flux_vl<<<blocks,threads>>>(g, W_trac_mid.species(s), W_g, flux_trac.species(s), _D, _gas_floor, _boundary);
    check_CUDA_errors("_calc_diff_flux_vl");

    _set_boundary_flux<<<blocks,threads>>>(g, _boundary, flux);
    _set_boundary_flux<<<blocks_trac,threads>>>(g, _boundary, flux_trac.flat());
    check_CUDA_errors("_set_boundary_flux");
    _update_Sig<<<blocks,threads>>>(g, W_d, W_g, dt, flux, _floor);
    _update_Sig<<<blocks_trac,threads>>>(g, W_trac.flat(), W_g, dt, flux_trac.flat(), 1e-100*_floor);
    check_CUDA_errors("_update_Sig");
    cudaDeviceSynchronize();

    sizes.update_sizes(W_g, W_d, W_trac);

    if (use_full_stokes) {
        calculate_dust_vel<true>(g, W_d, W_g, _cs, _star, sizes, _D, _mu, _alpha, _floor);
    }
    else {
        calculate_dust_vel<false>(g, W_d, W_g, _cs, _star, sizes, _D, _mu, _alpha, _floor);
    }

    _update_tracers<<<blocks_trac,threads>>>(g, W_trac.flat(), W_g, mol.ice.flat(), 1e-100*_floor);

    // vapour update: all vapours diffuse with D_vap

    dim3 threads_vap(512,1,1) ;
    dim3 blocks_vap((NR+511)/512,(g.Nphi + 2*g.Nghost), 1) ;
    // All the vapours at once
    dim3 threads_vaps(32,1,16) ;
    dim3 blocks_vaps((NR+31)/32,1,(Ns+15)/16) ;

    if (_boundary & BoundaryFlags::set_ext_R_inner || _boundary & BoundaryFlags::set_ext_R_outer) {
        copy_boundaries<<<blocks_vaps,threads_vaps>>>(g, W_trac_vap, W_trac_vap_mid, _boundary);
    }

    _set_bounds_d<<<blocks_vaps,threads_vaps>>>(g, W_trac_vap, _boundary, 1e-100*_floor);
    check_CUDA_errors("_set_bounds_d");

    for (int s=0; s<Ns; s++) {
        Field3DRef<Prims1D> W_s = entry(W_trac_vap, s), W_mid_s = entry(W_trac_vap_mid, s) ;
        Field3DRef<double> flux_s = entry(flux_tracvap, s) ;

        // Calc donor cell flux

        _calc_diff_flux<<<blocks_vap,threads_vap>>>(g, W_s, W_g, flux_s, D_vap, _gas_floor, _boundary);
        check_CUDA_errors("_calc_diff_flux");

        // Update quantities a half time step
        _set_boundary_flux<<<blocks_vap,threads_vap>>>(g, _boundary, flux_s);
        check_CUDA_errors("_set_boundary_flux");
        _update_mid_Sig<<<blocks_vap,threads_vap>>>(g, W_mid_s, W_s, W_g, dt, flux_s, 1e-100*_floor);
        check_CUDA_errors("_update_mid_Sig");
        _set_bounds_d<<<blocks_vap,threads_vap>>>(g, W_mid_s, _boundary, 1e-100*_floor);
        check_CUDA_errors("_set_bounds_d");

        // Compute fluxes with Van Leer

        _calc_diff_flux_vl<<<blocks_vap,threads_vap>>>(g, W_mid_s, W_g, flux_s, D_vap, _gas_floor, _boundary);
        check_CUDA_errors("_calc_diff_flux_vl");

        _set_boundary_flux<<<blocks_vap,threads_vap>>>(g, _boundary, flux_s);
        check_CUDA_errors("_set_boundary_flux");
        _update_Sig<<<blocks_vap,threads_vap>>>(g, W_s, W_g, dt, flux_s, 1e-100*_floor);
        check_CUDA_errors("_update_Sig");
    }

    _update_tracer_vap<<<blocks_vap,threads_vap>>>(g, W_trac_vap, W_g, mol, 1e-100*_floor);
}

template<bool use_full_stokes>
void DustDyn1D<use_full_stokes>::operator() (Grid& g, Grid& g2D, Field3D<Prims1D>& W_d, Field<Prims1D>& W_g, Field<Prims>& W_g2D, double dt) {

    dim3 threads(32,1,16) ;
    dim3 blocks((g.NR + 2*g.Nghost+31)/32,1,(W_d.Nd+31)/32) ;

    // calculate advection-diffusion

    Field3D<Prims1D> W_d_mid = Field3D<Prims1D>(g.NR+2*g.Nghost,1+2*g.Nghost,W_d.Nd);

    if (_boundary & BoundaryFlags::const_Mdot_R_inner || _boundary & BoundaryFlags::const_Mdot_R_outer) {
        throw std::runtime_error("Const Mdot BC not implemented for 1D dust, please change") ;
    } 

    if (_boundary & BoundaryFlags::set_ext_R_inner || _boundary & BoundaryFlags::set_ext_R_outer) {
        copy_boundaries<<<blocks,threads>>>(g, W_d, W_d_mid, _boundary);
    }

    Field3D<double> flux = Field3D<double>(g.NR+2*g.Nghost,1+2*g.Nghost,W_d.Nd);

    _set_bounds_d<<<blocks,threads>>>(g, W_d, _boundary, _floor);
    check_CUDA_errors("_set_bounds_d");

    // Calc donor cell flux

    _calc_diff_flux<<<blocks,threads>>>(g, W_d, W_g, flux, _D, _gas_floor, _boundary);
    check_CUDA_errors("_set_bounds_d");

    // Update quantities a half time step
    _set_boundary_flux<<<blocks,threads>>>(g, _boundary, flux);
    check_CUDA_errors("_set_boundary_flux");
    _update_mid_Sig<<<blocks,threads>>>(g, W_d_mid, W_d, W_g, dt, flux, _floor);
    check_CUDA_errors("_update_mid_Sig");
    (void) cudaDeviceSynchronize();
    if (use_full_stokes) {
        calculate_dust_vel<true>(g, g2D, W_d_mid, W_g, W_g2D, _cs, _star, _sizes, _D, _mu, _alpha, _floor);
    }
    else {
        calculate_dust_vel<false>(g, g2D, W_d_mid, W_g, W_g2D, _cs, _star, _sizes, _D, _mu, _alpha, _floor);
    }

    _set_bounds_d<<<blocks,threads>>>(g, W_d_mid, _boundary, _floor);
    check_CUDA_errors("_set_bounds_d");

    // Compute fluxes with Van Leer

    _calc_diff_flux_vl<<<blocks,threads>>>(g, W_d_mid, W_g, flux, _D, _gas_floor, _boundary);
    check_CUDA_errors("_calc_diff_flux_vl");

    _set_boundary_flux<<<blocks,threads>>>(g, _boundary, flux);
    check_CUDA_errors("_set_boundary_flux");
    _update_Sig<<<blocks,threads>>>(g, W_d, W_g, dt, flux, _floor);
    check_CUDA_errors("_update_Sig");
    (void) cudaDeviceSynchronize();
    if (use_full_stokes) {
        calculate_dust_vel<true>(g, g2D, W_d, W_g, W_g2D, _cs, _star, _sizes, _D, _mu, _alpha, _floor);
    }
    else {
        calculate_dust_vel<false>(g, g2D, W_d, W_g, W_g2D, _cs, _star, _sizes, _D, _mu, _alpha, _floor);
    }
}

template<bool use_full_stokes>
double DustDyn1D<use_full_stokes>::get_CFL_limit(const Grid& g, const Field3D<Prims1D>& W_dust, const Field<Prims1D>& W_gas) {
    double CFL_min = std::numeric_limits<double>::max();
    for (int i=g.Nghost; i<g.NR+g.Nghost; i++) {
        double CFL_k = std::numeric_limits<double>::max();
        for (int k=0; k<W_dust.Nd; k++) {

            if (W_dust(i,g.Nghost,k).Sig < 10.*W_gas(i,g.Nghost).Sig*_floor) { continue; }

            double dtR = fabs(g.dRe(i)/W_dust(i,g.Nghost,k).v_R);
            CFL_k = std::min(CFL_k, _CFL_adv*dtR);
            
            if (_D(i,g.Nghost,k) != 0) {
                dtR = abs(g.dRe(i)*g.dRe(i) * W_gas(i,g.Nghost).Sig / _D(i,g.Nghost,k));
                CFL_k = std::min(CFL_k, _CFL_diff*dtR);
            }
        }
        CFL_min = std::min(CFL_min, CFL_k);
    } 
    return CFL_min;
}

template class DustDyn1D<true>;
template class DustDyn1D<false>;