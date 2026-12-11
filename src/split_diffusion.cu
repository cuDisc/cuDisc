#include <algorithm>
#include <cmath>

#include "split_diffusion.h"
#include "diffusion_device.h"
#include "flags.h"
#include "reductions.h"
#include "super_stepping.h"
#include "utils.h"

/* The diffusive fluxes are those of DustDynamics (compute_diff_fluxR/Z in
 * dustdynamics.cu), written per face as sums of differences of c = rho_d/rho_g:
 *
 *   R face (between i-1 and i):
 *     F = -a0 (c[i,j] - c[i-1,j]) - a1 (c[i,j] - c[i,j+1]) - a2 (c[i-1,j-1] - c[i-1,j])
 *   Z face (between j-1 and j):
 *     F = -b0 (c[i,j] - c[i,j-1]) - b1 (c[i,j] - c[i+1,j]) - b2 (c[i-1,j-1] - c[i,j-1])
 *
 * with only the normal term next to gas-floor cells, no flux between floor
 * cells, and the flux limiter |F| <~ 0.5 (rho_l + rho_r) c_s. The coefficients
 * are computed once per call (D of bin 0; compute_D gives the same D for every
 * size). Faces on the grid boundaries carry no flux. Ghost cells used by the
 * cross terms are mapped to the interior: mirrored at the mid-plane, nearest
 * interior cell elsewhere.
 */
__device__ inline int _jmap(const GridRef& g, int j) {
    if (j < g.Nghost) return 2*g.Nghost - 1 - j ;
    if (j >= g.Nphi + g.Nghost) return g.Nphi + g.Nghost - 1 ;
    return j ;
}
__device__ inline int _imap(const GridRef& g, int i) {
    return min(max(i, g.Nghost), g.NR + g.Nghost - 1) ;
}

__global__ void _split_diff_coeffs(GridRef g, Field3DConstRef<double> D, FieldConstRef<Prims> wg,
                                   double gas_floor, Field3DRef<double> CR, Field3DRef<double> CZ) {
    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    double fl = 1.1*gas_floor ;

    // Face coefficients: R face i (left of cell i), Z face j (below cell j)
    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            for (int n=0; n<3; n++) CR(i,j,n) = CZ(i,j,n) = 0 ;
            bool in_j = j >= g.Nghost && j < g.Nphi+g.Nghost ;
            bool in_i = i >= g.Nghost && i < g.NR+g.Nghost ;

            if (in_j && i > g.Nghost && i < g.NR+g.Nghost &&
                wg(i-1,j).rho > fl && wg(i,j).rho > fl) {
                fluxes fi = left_side_flux(g, D, i, j, 0) ;
                if (wg(i,_jmap(g,j+1)).rho <= fl || wg(i-1,_jmap(g,j-1)).rho <= fl) {
                    CR(i,j,0) = fi.R.R ;
                }
                else {
                    fluxes fj = right_side_flux(g, D, i-1, j, 0) ;
                    CR(i,j,0) = (1 - fi.w.R) * fi.R.R + fj.w.R * fj.R.R ;
                    CR(i,j,1) = (1 - fi.w.R) * fi.R.Z ;
                    CR(i,j,2) = fj.w.R * fj.R.Z ;
                }
            }
            if (in_i && j > g.Nghost && j < g.Nphi+g.Nghost &&
                wg(i,j-1).rho > fl && wg(i,j).rho > fl) {
                fluxes fi = right_side_flux(g, D, i, j, 0) ;
                if (wg(_imap(g,i+1),j).rho <= fl || wg(_imap(g,i-1),j-1).rho <= fl) {
                    CZ(i,j,0) = fi.Z.Z ;
                }
                else {
                    fluxes fj = left_side_flux(g, D, i, j-1, 0) ;
                    CZ(i,j,0) = (1 - fi.w.Z) * fi.Z.Z + fj.w.Z * fj.Z.Z ;
                    CZ(i,j,1) = (1 - fi.w.Z) * fi.Z.R ;
                    CZ(i,j,2) = fj.w.Z * fj.Z.R ;
                }
            }
        }
    }
}

// Forward-Euler limit of each cell (Gershgorin): each term a (c_p - c_q) of a
// face adds at most 2 |a| area / (V rho_g) to the row sum of |entries|.
__global__ void _split_diff_dtFE(GridRef g, FieldConstRef<Prims> wg, Field3DConstRef<double> CR,
                                 Field3DConstRef<double> CZ, FieldRef<double> dt_FE) {
    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            bool interior = i >= g.Nghost && i < g.NR+g.Nghost && j >= g.Nghost && j < g.Nphi+g.Nghost ;
            dt_FE(i,j) = 1e300 ;
            if (!interior) continue ;
            double s = 0 ;
            for (int n=0; n<3; n++)
                s += (fabs(CR(i,j,n)) * g.area_R(i,j) + fabs(CR(i+1,j,n)) * g.area_R(i+1,j) +
                      fabs(CZ(i,j,n)) * g.area_Z(i,j) + fabs(CZ(i,j+1,n)) * g.area_Z(i,j+1)) ;
            if (s > 0) dt_FE(i,j) = g.volume(i,j)*wg(i,j).rho/s ;
        }
    }
}

__device__ inline double _c(const GridRef& g, const Field3DConstRef<double>& u, const FieldConstRef<Prims>& wg,
                            int i, int j, int k) {
    i = _imap(g, i) ; j = _jmap(g, j) ;
    return u(i,j,k)/wg(i,j).rho ;
}

// Flux limiter of DustDynamics
__device__ inline double _limit(double F, double rho_l, double rho_r, double cs) {
    if (F == 0) return 0 ;
    double Flim = 0.5*(rho_l + rho_r)*cs ;
    return F * pow(1 + pow(F/Flim, 10.), -1./10.) ;
}

__device__ inline double _flux_R(const GridRef& g, const Field3DConstRef<double>& C, const Field3DConstRef<double>& u,
                                 const FieldConstRef<Prims>& wg, const FieldConstRef<double>& cs, int i, int j, int k) {
    double a0 = C(i,j,0), a1 = C(i,j,1), a2 = C(i,j,2) ;
    if (a0 == 0 && a1 == 0 && a2 == 0) return 0 ;
    double c = _c(g,u,wg,i,j,k), cl = _c(g,u,wg,i-1,j,k) ;
    double F = - a0 * (c - cl) ;
    if (a1 != 0) F -= a1 * (c - _c(g,u,wg,i,j+1,k)) ;
    if (a2 != 0) F -= a2 * (_c(g,u,wg,i-1,j-1,k) - cl) ;
    return _limit(F, u(i-1,j,k), u(i,j,k), cs(i,j)) ;
}

__device__ inline double _flux_Z(const GridRef& g, const Field3DConstRef<double>& C, const Field3DConstRef<double>& u,
                                 const FieldConstRef<Prims>& wg, const FieldConstRef<double>& cs, int i, int j, int k) {
    double b0 = C(i,j,0), b1 = C(i,j,1), b2 = C(i,j,2) ;
    if (b0 == 0 && b1 == 0 && b2 == 0) return 0 ;
    double c = _c(g,u,wg,i,j,k), cl = _c(g,u,wg,i,j-1,k) ;
    double F = - b0 * (c - cl) ;
    if (b1 != 0) F -= b1 * (c - _c(g,u,wg,i+1,j,k)) ;
    if (b2 != 0) F -= b2 * (_c(g,u,wg,i-1,j-1,k) - cl) ;
    return _limit(F, u(i,j-1,k), u(i,j,k), cs(i,j)) ;
}

/* Rate of change of the densities (entries 0..Nd-1 of u): the divergence of
 * the face fluxes. Each face flux is evaluated by both of its cells with
 * identical inputs, so the update conserves mass to round-off. With
 * with_fluxes, entries Nd..2Nd-1 and 2Nd..3Nd-1 of dudt are the fluxes through
 * the R face on the left and the Z face below of each cell: the RKL2 recursion
 * is linear, so applied to these "rates" it gives the time-integrated fluxes
 * of the step.
 */
__global__ void _split_diff_rate(GridRef g, Field3DConstRef<double> CR, Field3DConstRef<double> CZ,
                                 FieldConstRef<Prims> wg, FieldConstRef<double> cs,
                                 Field3DConstRef<double> u, Field3DRef<double> dudt, int Nd, bool with_fluxes) {
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int kstride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;
    int istride = gridDim.z * blockDim.z ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            bool interior = i >= g.Nghost && i < g.NR+g.Nghost && j >= g.Nghost && j < g.Nphi+g.Nghost ;
            for (int k=kidx; k<Nd; k+=kstride) {
                if (!interior) {
                    dudt(i,j,k) = 0 ;
                    if (with_fluxes) dudt(i,j,Nd+k) = dudt(i,j,2*Nd+k) = 0 ;
                    continue ;
                }
                double FR = _flux_R(g, CR, u, wg, cs, i, j, k), FZ = _flux_Z(g, CZ, u, wg, cs, i, j, k) ;
                double div =
                    (FR * g.area_R(i,j) - _flux_R(g, CR, u, wg, cs, i+1, j, k) * g.area_R(i+1,j)) +
                    (FZ * g.area_Z(i,j) - _flux_Z(g, CZ, u, wg, cs, i, j+1, k) * g.area_Z(i,j+1)) ;
                dudt(i,j,k) = div/g.volume(i,j) ;
                if (with_fluxes) {
                    dudt(i,j,Nd+k) = FR ;
                    dudt(i,j,2*Nd+k) = FZ ;
                }
            }
        }
    }
}

/* Copy the dust densities into U, and zero the integrated fluxes. */
__global__ void _split_diff_pack(GridRef g, Field3DConstRef<Prims> wd, Field3DRef<double> U) {
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int kstride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;
    int istride = gridDim.z * blockDim.z ;
    int Nd = wd.Nd ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride)
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride)
            for (int k=kidx; k<Nd; k+=kstride) {
                U(i,j,k) = wd(i,j,k).rho ;
                U(i,j,Nd+k) = U(i,j,2*Nd+k) = 0 ;
            }
}

/* Velocities after diffusion. As in DustDynamics, a diffusive mass flux
 * carries the velocity of the cell it leaves (with the angular momentum per
 * unit mass v_phi R_face). The new velocity is the mass-weighted mean of the
 * dust staying in the cell and the dust entering it over the step (from the
 * integrated fluxes), so it lies between the old velocities of the cell and
 * its neighbours even for long super-steps. Written to v_new, as the old
 * velocities of the neighbours are still needed.
 */
__global__ void _split_diff_velocities(GridRef g, Field3DConstRef<Prims> wd, Field3DConstRef<double> U,
                                       Field3DRef<Prims> v_new) {
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int kstride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;
    int istride = gridDim.z * blockDim.z ;
    int Nd = wd.Nd ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int k=kidx; k<Nd; k+=kstride) {
                double m_in = 0, m_out = 0, p_R = 0, l_phi = 0, p_Z = 0 ;

                auto add = [&](double m, int id, int jd, double R_face) {
                    if (m > 0) {   // into (i,j) from (id,jd)
                        m_in += m ;
                        p_R += m * wd(id,jd,k).v_R ;
                        l_phi += m * wd(id,jd,k).v_phi * R_face ;
                        p_Z += m * wd(id,jd,k).v_Z ;
                    }
                    else m_out -= m ;
                } ;
                // Faces carry no flux on the grid boundaries, so the donors are interior cells
                add( U(i,  j,  Nd+k)   * g.area_R(i,  j),   i-1, j,   g.Re(i)) ;
                add(-U(i+1,j,  Nd+k)   * g.area_R(i+1,j),   i+1, j,   g.Re(i+1)) ;
                add( U(i,  j,  2*Nd+k) * g.area_Z(i,  j),   i,   j-1, g.Rc(i)) ;
                add(-U(i,  j+1,2*Nd+k) * g.area_Z(i,  j+1), i,   j+1, g.Rc(i)) ;

                Prims w = wd(i,j,k) ;
                if (m_in > 0) {
                    double m_stay = fmax(w.rho*g.volume(i,j) - m_out, 0.) ;
                    double m = m_stay + m_in ;
                    w.v_R = (m_stay * w.v_R + p_R) / m ;
                    w.v_phi = (m_stay * w.v_phi * g.Rc(i) + l_phi) / (m * g.Rc(i)) ;
                    w.v_Z = (m_stay * w.v_Z + p_Z) / m ;
                }
                v_new(i,j,k) = w ;
            }
        }
    }
}

/* Copy back the densities and new velocities. Negative densities are set to
 * the floor (with the velocities of DustDynamics' floor) and the mass added
 * recorded.
 */
__global__ void _split_diff_unpack(GridRef g, Field3DRef<Prims> wd, Field3DConstRef<double> U,
                                   Field3DConstRef<Prims> v_new, FieldConstRef<Prims> wg,
                                   double floor, double* added) {
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int kstride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;
    int istride = gridDim.z * blockDim.z ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int k=kidx; k<wd.Nd; k+=kstride) {
                if (U(i,j,k) > 0) {
                    wd(i,j,k) = v_new(i,j,k) ;
                    wd(i,j,k).rho = U(i,j,k) ;
                }
                else {
                    double fl = floor*wg(i,j).rho ;
                    atomicAdd(added, (fl - U(i,j,k))*g.volume(i,j)) ;
                    wd(i,j,k) = {fl, 0., wg(i,j).v_phi, 0.} ;
                }
            }
        }
    }
}

static dim3 _threads3D(32,4,2) ;
static dim3 _blocks3D(const Grid& g, int Nd) {
    return dim3((Nd+31)/32, (g.Nphi+2*g.Nghost+3)/4, (g.NR+2*g.Nghost+1)/2) ;
}

SplitDiffusion::SplitDiffusion(const Grid& g, int n_spec, double floor, double gas_floor, double max_dt_ratio)
  : _CR(create_field3D<double>(g, 3)), _CZ(create_field3D<double>(g, 3)), _U(create_field3D<double>(g, 3*n_spec)),
    _v_new(create_field3D<Prims>(g, n_spec)),
    _dt_FE(create_field<double>(g)), _added(make_CudaArray<double>(1)),
    _floor(floor), _gas_floor(gas_floor), _max_dt_ratio(max_dt_ratio), _dt_explicit(1e300)
{
    _added[0] = 0 ;
}

void SplitDiffusion::update_coefficients(const Grid& g, const Field<Prims>& w_gas, const Field3D<double>& D) {
    dim3 threads(16,16) ;
    dim3 blocks((g.NR+2*g.Nghost+15)/16, (g.Nphi+2*g.Nghost+15)/16) ;
    _split_diff_coeffs<<<blocks,threads>>>(g, D, w_gas, _gas_floor, _CR, _CZ) ;
    check_CUDA_errors("_split_diff_coeffs") ;
    _split_diff_dtFE<<<blocks,threads>>>(g, w_gas, _CR, _CZ, _dt_FE) ;
    check_CUDA_errors("_split_diff_dtFE") ;

    // Minimum over the grid: along R, then over the last column
    Reduction::scan_R_min(g, _dt_FE) ;
    cudaDeviceSynchronize() ;
    int NR = g.NR + 2*g.Nghost ;
    _dt_explicit = 1e300 ;
    for (int j=0; j<g.Nphi+2*g.Nghost; j++)
        _dt_explicit = std::min(_dt_explicit, _dt_FE(NR-1, j)) ;
}

void SplitDiffusion::rate(const Grid& g, const Field<Prims>& w_gas, const Field<double>& cs,
                          const Field3D<double>& rho, Field3D<double>& drho_dt) const {
    _split_diff_rate<<<_blocks3D(g, rho.Nd), _threads3D>>>(g, _CR, _CZ, w_gas, cs, rho, drho_dt, rho.Nd, false) ;
    check_CUDA_errors("_split_diff_rate") ;
}

int SplitDiffusion::operator()(const Grid& g, Field3D<Prims>& w_dust, const Field<Prims>& w_gas,
                               const Field3D<double>& D, const Field<double>& cs, double dt) {

    update_coefficients(g, w_gas, D) ;

    int Nd = w_dust.Nd ;
    dim3 blocks = _blocks3D(g, Nd) ;
    _split_diff_pack<<<blocks,_threads3D>>>(g, w_dust, _U) ;
    check_CUDA_errors("_split_diff_pack") ;

    // Densities, and the fluxes integrated over the step
    auto rate = [this, &g, &w_gas, &cs, blocks, Nd](const Field3D<double>& u, Field3D<double>& dudt) {
        _split_diff_rate<<<blocks, _threads3D>>>(g, _CR, _CZ, w_gas, cs, u, dudt, Nd, true) ;
        check_CUDA_errors("_split_diff_rate") ;
    } ;

    // Sub-cycle super-steps longer than max_dt_ratio * dt_explicit
    int n_sub = std::max(1, (int) std::ceil(dt / (_max_dt_ratio*_dt_explicit))) ;
    double dt_sub = dt / n_sub ;
    int steps = SuperStepping::num_steps_required(dt_sub, _dt_explicit) ;
    SuperStepping sts(g, steps) ;
    for (int n=0; n<n_sub; n++)
        sts(rate, _U, dt_sub) ;

    _split_diff_velocities<<<blocks,_threads3D>>>(g, w_dust, _U, _v_new) ;
    check_CUDA_errors("_split_diff_velocities") ;
    _split_diff_unpack<<<blocks,_threads3D>>>(g, w_dust, _U, _v_new, w_gas, _floor, _added.get()) ;
    check_CUDA_errors("_split_diff_unpack") ;

    return n_sub*steps ;
}

double SplitDiffusion::added_mass() const {
    cudaDeviceSynchronize() ;
    return _added[0] ;
}

void SplitDiffusion::set_added_mass(double m) {
    cudaDeviceSynchronize() ;
    _added[0] = m ;
}
