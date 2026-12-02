#include <iostream>
#include <fstream>
#include <algorithm>
#include <cassert>
#include <stdexcept>
#include <type_traits>

#include "icevapour.h"
#include "dustdynamics.h"
#include "constants.h"
#include "reductions.h"
#include "utils.h"

/*  Implicit scheme

Solve, for each species s, the system:

    drho_vap,s/dt = -sum_n(R_a,sn) rho_vap,s + sum_n(R_d,sn rho_ice,sn)

    drho_ice,sn/dt = R_a,sn rho_vap,s - R_d,sn rho_ice,sn

The species are coupled only through the rates: through the grain sizes, and
for MantleModel::shared through the number of monolayers in the desorption
rate. Both are lagged and converged by the fixed-point iteration in
imp_update.
*/

// Molecules

std::vector<IceSpecies> Molecules::check_species(std::vector<IceSpecies> species) {
    if (species.empty() || species.size() > MAX_ICE_SPECIES)
        throw std::invalid_argument("Molecules: the number of species must be between 1 and MAX_ICE_SPECIES (" +
                                    std::to_string(MAX_ICE_SPECIES) + ")") ;
    return species ;
}

Molecules::Molecules(Grid& g, std::vector<IceSpecies> species, int ndust, std::vector<std::string> names)
  : _g(g), _ndust(ndust), _species(check_species(std::move(species))), _names(std::move(names)),
    vap(create_field3D<double>(g, num_species())),
    ice(create_field4D<double>(g, num_species(), ndust))
{
    if (_names.empty())
        _names.resize(num_species()) ;
    if ((int) _names.size() != num_species())
        throw std::invalid_argument("Molecules: give one name per species, or none") ;

    set_all(_g, vap, 0.) ;
    set_all(_g, ice.flat(), 0.) ;
}

std::string Molecules::file_base(int s) const {
    if (!_names[s].empty())
        return "mol_" + _names[s] ;
    if (num_species() == 1)
        return "mol" ;
    return "mol_" + std::to_string(s) ;
}

/* File format (per species): NR, NZ, ndust (ints), then for each cell
 * (i, j) the vapour density followed by the ice density in each size bin.
 */
void Molecules::write(std::filesystem::path dir, const std::string& out) const {

    (void) cudaDeviceSynchronize() ;

    int NR = _g.NR+2*_g.Nghost, NZ = _g.Nphi+2*_g.Nghost, nd = _ndust ;

    for (int s=0; s<num_species(); s++) {
        std::ofstream f(dir / (file_base(s) + "_" + out + ".dat"), std::ios::binary);
        if (!f)
            throw std::runtime_error("Molecules::write: could not open the output file for species " + std::to_string(s)) ;

        f.write((char*) &NR, sizeof(int));
        f.write((char*) &NZ, sizeof(int));
        f.write((char*) &nd, sizeof(int));
        for (int i=0; i<NR; i++) {
            for (int j=0; j<NZ; j++) {
                double rho = vap(i,j,s) ;
                f.write((char*) &rho, sizeof(double));
                for (int k=0; k<nd; k++) {
                    rho = ice(i,j,s,k) ;
                    f.write((char*) &rho, sizeof(double));
                }
            }
        }
    }
}

void Molecules::read(std::filesystem::path dir, const std::string& out) {

    (void) cudaDeviceSynchronize() ;

    int NR = _g.NR+2*_g.Nghost, NZ = _g.Nphi+2*_g.Nghost, nd = _ndust ;

    for (int s=0; s<num_species(); s++) {
        std::filesystem::path file = dir / (file_base(s) + "_" + out + ".dat") ;
        std::ifstream f(file, std::ios::binary);
        if (!f)
            throw std::runtime_error("Molecules::read: could not open " + file.string()) ;

        int NR_f, NZ_f, nd_f ;
        f.read((char*) &NR_f, sizeof(int));
        f.read((char*) &NZ_f, sizeof(int));
        f.read((char*) &nd_f, sizeof(int));
        if (NR_f != NR || NZ_f != NZ || nd_f != nd)
            throw std::runtime_error("Molecules::read: " + file.string() + " does not match the grid / number of grain sizes") ;

        for (int i=0; i<NR; i++) {
            for (int j=0; j<NZ; j++) {
                f.read((char*) &vap(i,j,s), sizeof(double));
                for (int k=0; k<nd; k++) {
                    f.read((char*) &ice(i,j,s,k), sizeof(double));
                }
            }
        }
        if (!f)
            throw std::runtime_error("Molecules::read: " + file.string() + " is too short") ;
    }
}

MoleculesRef::MoleculesRef(Molecules& mol)
  : Ns(mol.num_species()), vap(mol.vap), ice(mol.ice)
{
    for (int s=0; s<Ns; s++)
        species[s] = mol.species(s) ;
}

// Rates

__host__ __device__
double nu_i(const IceSpecies& sp, double N_s) {

    double nu_0 = std::sqrt(2*N_s*k_B / (m_H * M_PI*M_PI));

    return nu_0 * std::sqrt(sp.T_bind/(sp.m_mol/m_H));
}

/* Number of monolayers that set the desorption rate of species s on grains of
 * size bin k, given the number of surface sites per unit volume
 * (4 pi a^2 N_s n_k): the species' own for independent mantles, or the total
 * over species for a shared mantle.
 */
__host__ __device__
double num_layers(const MoleculesRef& mol, Field4DConstRef<double> ice, double sites, MantleModel mantle,
                  int i, int j, int s, int k) {

    if (mantle == MantleModel::independent)
        return ice(i,j,s,k) / max(sites * mol.species[s].m_mol, 1e-100) ;

    double N = 0 ;
    for (int l=0; l<mol.Ns; l++)
        N += ice(i,j,l,k) / max(sites * mol.species[l].m_mol, 1e-100) ;
    return N ;
}

// Desorption rate (per unit ice mass) for thermal rate R and photon flux
// term R_ph, limited to the surface layer: zeroth order for N >> 1.
__host__ __device__
double desorption_rate(double R, double N) {
    return R * (-expm1(-N)) / max(N, 1e-100) ;
}

// Photodesorbing photons (UV, from the radiation field and F_UV, and
// cosmic-ray induced) per unit grain area and time
__host__ __device__
double photon_flux(Field3DConstRef<double> J, FieldRef<Prims> Wg, FieldRef<double> F_UV, int Jbin_idx, double* lam_bins,
                   double area_tot, int i, int j) {

    double gamma_UV = 0.;

    for (int l=0; l<Jbin_idx; l++) {
        double E_phot = 6.6260755e-27 * c_light/(lam_bins[l]/1.e4);
        gamma_UV += max(J(i,j,l)/(E_phot), 0.);
    }
    gamma_UV += F_UV(i,j);

    double eta_CR = 1.e-17;
    double n_H = 2. * Wg(i,j)[0]/ (2.8*m_H);

    double gamma_CR = 0.15*eta_CR*n_H / max(area_tot,1e-100);

    return gamma_UV + gamma_CR ;
}

// Adsorption rate (2D)
__host__ __device__
double adsorption_rate(const IceSpecies& sp, double T, Grain grain, double rho_k, double m_k) {

    double v_th = std::sqrt(8.*k_B*T/(M_PI*sp.m_mol));

    return M_PI * grain.a * grain.a * v_th * rho_k / m_k;
}

// Adsorption rate (1D, vertically integrated over the gas scale height)
__host__ __device__
double adsorption_rate_1D(GridRef& g, const IceSpecies& sp, double T, Grain grain, double Sig_k, double m_k,
                          double mu, double GMstar, int i) {

    double v_th = std::sqrt(8.*k_B*T/(M_PI*sp.m_mol));

    double H = std::sqrt(k_B*T*g.Rc(i)*g.Rc(i)*g.Rc(i)/(mu*m_H*GMstar));

    return M_PI * grain.a * grain.a * v_th * Sig_k / m_k / (std::sqrt(2.*M_PI)*H);
}


// Grain sizes

void SizeGridIce::set_ice_densities(const std::vector<RealType>& rho_m_ice) {
    if (rho_m_ice.empty() || rho_m_ice.size() > MAX_ICE_SPECIES)
        throw std::invalid_argument("SizeGridIce: the number of ice densities must be between 1 and MAX_ICE_SPECIES") ;

    _rho_m_ice.n = (int) rho_m_ice.size() ;
    for (int s=0; s<_rho_m_ice.n; s++)
        _rho_m_ice.rho[s] = rho_m_ice[s] ;
}

// Number of ice species in rho_ice: it holds the species one after another,
// each with the size bins of rho_dust
static int num_ice_species(DensityView rho_dust, DensityView rho_ice, const IceDensities& rho_mi) {
    if (rho_ice.Nd % rho_dust.Nd != 0)
        throw std::invalid_argument("SizeGridIce: the ice density must have the size bins of the dust for each species") ;
    int Ns = rho_ice.Nd / rho_dust.Nd ;
    if (!rho_mi.valid_for(Ns))
        throw std::invalid_argument("SizeGridIce: give one ice density, or one per ice species") ;
    return Ns ;
}

__global__ void _update_sizegrid(GridRef g, Field3DRef<Grain> grains, DensityView rho_dust, DensityView rho_ice, const RealType* m,
                                 RealType rho_ms, IceDensities rho_mi) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    int Nd = rho_dust.Nd ;
    int Ns = rho_ice.Nd / Nd ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int k=kidx; k<Nd; k+=kstride) {
                double rho_d = max(rho_dust(i,j,k),1e-200) ;
                // Ice without a (significant) refractory core gives unbounded grain sizes
                // and NaN coagulation rates. This happens when coagulation drains a bin:
                // the dust and ice are integrated separately, so their residuals are
                // round-off and their ratio is meaningless (ice/dust ~ 1e155 was seen,
                // a ~ 1e47 cm, whose mass overflows the single-precision kernel). Cap
                // the ice carried by a grain at max_ice_to_dust times its core mass, for
                // the size and density only (the ice tracers are unchanged). The cap is
                // generous, since condensation near ice lines can give small grains a
                // large ice/dust ratio, but bounds the size to <~ 2500 a_core, keeping the
                // grain masses finite in the single-precision kernel (for the largest bins
                // m1*m2 can overflow, which only zeroes their negligible Brownian term).
                const double max_ice_to_dust = 1e10 ;
                double rho_i = 0, vol_i = 0 ;
                if (rho_d != 1e-200) {
                    for (int s=0; s<Ns; s++) {
                        double rho_is = max(rho_ice(i,j,s*Nd + k), 0.) ;
                        rho_i += rho_is ;
                        vol_i += rho_is/(rho_d * rho_mi[s]) ;
                    }
                    if (rho_i > max_ice_to_dust*rho_d) {
                        double f = max_ice_to_dust*rho_d / rho_i ;
                        rho_i *= f ;
                        vol_i *= f ;
                    }
                }
                double rho_1 = (vol_i + 1./rho_ms);
                grains(i,j,k).a = pow((3.*m[k]/(4.*M_PI)) * rho_1, 1./3.);
                grains(i,j,k).rho = (rho_i + rho_d) / (rho_d * rho_1);
            }
        }
    }

}


/* The implicit ice-vapour update (2D) is split into per-species and per-cell
 * steps, so the per-species work runs in parallel with the species index
 * (contiguous in memory) on threadIdx.x. The sums over the grain sizes are
 * done with Reduction::sum_species:
 *   1. area_tot = sum_k pi a_k^2 n_k
 *   2. adsorption / desorption rates R_a, R_d of each ice species s and size k,
 *        A_s = sum_k R_d dt rho0_sk / (1 + R_d dt),  B_s = sum_k R_a dt / (1 + R_d dt)
 *   3. vapour: rho_v,s = (rho0_v,s + A_s) / (1 + B_s)
 *   4. ice:    rho_sk = (rho0_sk + R_a dt rho_v,s) / (1 + R_d dt)
 */

// Grain surface area of each grain size, pi a^2 n
__global__ void _area_terms(GridRef g, Field3DRef<Prims> W, Field3DRef<Grain> grains, const RealType* m, Field3DRef<double> area) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride)
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride)
            for (int k=kidx; k<area.Nd; k+=kstride)
                area(i,j,k) = M_PI * grains(i,j,k).a * grains(i,j,k).a * W(i,j,k)[0]/ m[k];
}

// Adsorption and desorption rates of each ice species and size, and their contributions to A and B
__global__ void _rates(GridRef g, Field3DRef<Prims> W, FieldRef<Prims> Wg, FieldConstRef<double> T, Field3DConstRef<double> J, Field3DRef<Grain> grains,
                       const RealType* m, double N_s, MoleculesRef mol, MantleModel mantle,
                       Field4DConstRef<double> ice, Field4DConstRef<double> ice_0, FieldRef<double> F_UV, int Jbin_idx, double* lam_bins,
                       FieldRef<double> area_tot, double dt,
                       Field4DRef<double> R_ads, Field4DRef<double> R_des, Field4DRef<double> A_terms, Field4DRef<double> B_terms) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    int Nd = ice.Nd ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int n=kidx; n<mol.Ns*Nd; n+=kstride) {
                int s = n / Nd, k = n - s*Nd ;
                IceSpecies sp = mol.species[s] ;

                double R_a = adsorption_rate(sp, T(i,j), grains(i,j,k), W(i,j,k)[0], m[k]) ;

                double R_d = 0 ;
                if (W(i,j,k)[0] != 0.) {
                    double sites = 4.*M_PI * grains(i,j,k).a * grains(i,j,k).a * N_s * W(i,j,k)[0] / m[k] ;
                    double N = num_layers(mol, ice, sites, mantle, i, j, s, k) ;

                    double R_th = nu_i(sp, N_s) * std::exp(-sp.T_bind/T(i,j));
                    double R_ph = photon_flux(J, Wg, F_UV, Jbin_idx, lam_bins, area_tot(i,j), i, j) * sp.Y_pd / (4. * N_s);

                    R_d = desorption_rate(R_th + R_ph, N) ;
                }

                R_ads(i,j,s,k) = R_a ;
                R_des(i,j,s,k) = R_d ;
                A_terms(i,j,s,k) = R_d * dt * ice_0(i,j,s,k) / (1. + R_d * dt);
                B_terms(i,j,s,k) = R_a * dt / (1. + R_d * dt);
            }
        }
    }
}

__global__ void _update_vapour(GridRef g, Field3DRef<double> vap, Field3DConstRef<double> vap_0,
                               Field3DConstRef<double> A, Field3DConstRef<double> B) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride)
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride)
            for (int s=0; s<vap.Nd; s++)
                vap(i,j,s) = (vap_0(i,j,s) + A(i,j,s)) / (1. + B(i,j,s));
}

__global__ void _update_ice(GridRef g, Field4DRef<double> ice, Field4DConstRef<double> ice_0, Field3DConstRef<double> vap,
                            Field4DConstRef<double> R_ads, Field4DConstRef<double> R_des, double dt) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    int Nd = ice.Nd ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride)
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride)
            for (int n=kidx; n<ice.Ns*Nd; n+=kstride) {
                int s = n / Nd, k = n - s*Nd ;
                ice(i,j,s,k) = (ice_0(i,j,s,k) + R_ads(i,j,s,k) * dt * vap(i,j,s))  / (1. + R_des(i,j,s,k) * dt);
            }
}

// 1D: one thread per cell does the whole update
__global__ void _implicit_update(GridRef g, Field3DRef<Prims1D> W, FieldRef<Prims1D> Wg, FieldConstRef<double> T, Field3DRef<Grain> grains,
                                 const RealType* m, double N_s, MoleculesRef mol, MantleModel mantle,
                                 Field4DRef<double> ice, Field3DRef<double> vap, Field4DConstRef<double> ice_0, Field3DConstRef<double> vap_0,
                                 double mu, double GMstar, double dt) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    int Ns = mol.Ns, Nd = ice.Nd ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {

            // Rates of all species at size k, from the current ice (so that
            // the shared mantle sees the same ice for every species)
            double R_a[MAX_ICE_SPECIES], R_d[MAX_ICE_SPECIES] ;
            auto rates = [&](int k) {
                double sites = 4.*M_PI * grains(i,j,k).a * grains(i,j,k).a * N_s * W(i,j,k)[0] / m[k] ;
                for (int s=0; s<Ns; s++) {
                    IceSpecies sp = mol.species[s] ;
                    R_a[s] = adsorption_rate_1D(g, sp, T(i,j), grains(i,j,k), W(i,j,k)[0], m[k], mu, GMstar, i) ;
                    R_d[s] = 0 ;
                    if (W(i,j,k)[0] != 0.) {
                        double N = num_layers(mol, ice, sites, mantle, i, j, s, k) ;
                        R_d[s] = desorption_rate(nu_i(sp, N_s) * std::exp(-sp.T_bind/T(i,j)), N) ;
                    }
                }
            } ;

            double A[MAX_ICE_SPECIES], B[MAX_ICE_SPECIES] ;
            for (int s=0; s<Ns; s++)
                A[s] = B[s] = 0 ;

            for (int k=0; k < Nd; k++) {
                rates(k) ;
                for (int s=0; s<Ns; s++) {
                    A[s] += R_d[s] * dt * ice_0(i,j,s,k) / (1. + R_d[s] * dt);
                    B[s] += R_a[s] * dt / (1. + R_d[s] * dt);
                }
            }

            for (int s=0; s<Ns; s++)
                vap(i,j,s) = (vap_0(i,j,s) + A[s]) / (1. + B[s]);

            for (int k=0; k < Nd; k++) {
                rates(k) ;
                for (int s=0; s<Ns; s++)
                    ice(i,j,s,k) = (ice_0(i,j,s,k) + R_a[s] * dt * vap(i,j,s))  / (1. + R_d[s] * dt);
            }
        }
    }

}

template<typename T>
__global__ void copy_initial_values(GridRef g, Field4DRef<double> ice, Field3DRef<double> vap, MoleculesRef mol,
                                    Field3DRef<T> w_nof, Field3DRef<T> w, FieldRef<T> wg, double floor) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    int n_grains = ice.Nd;

    // k = n_grains is the vapour
    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int k=kidx; k<=n_grains; k+=kstride) {
                if (k == n_grains) {
                    for (int s=0; s<mol.Ns; s++)
                        vap(i,j,s) = max(mol.vap(i,j,s) - 1.1e-100*floor*wg(i,j)[0], 0.);
                    continue ;
                }
                w_nof(i,j,k)[0] = max(w(i,j,k)[0] - 1.1*floor*wg(i,j)[0], 0.);
                for (int s=0; s<mol.Ns; s++) {
                    ice(i,j,s,k) = max(mol.ice(i,j,s,k) - 1.1e-100*floor*wg(i,j)[0], 0.);
                    if (w_nof(i,j,k)[0] == 0.) {
                        ice(i,j,s,k) = 0.;
                    }
                }
            }
        }
    }

}

// Copies the interior cells
__global__ void _copy_rhos(GridRef g, Field3DConstRef<double> rhos, Field3DRef<double> rhos_0) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int k=kidx; k<rhos.Nd; k+=kstride) {

                rhos_0(i,j,k) = rhos(i,j,k);
            }
        }
    }

}

template<typename T>
__global__ void copy_final_values(GridRef g, Field4DConstRef<double> ice, Field3DConstRef<double> vap, MoleculesRef mol, double floor, FieldRef<T> wg) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    int n_grains = ice.Nd;

    // k = n_grains is the vapour
    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int k=kidx; k<=n_grains; k+=kstride) {
                for (int s=0; s<mol.Ns; s++) {
                    if (k == n_grains)
                        mol.vap(i,j,s) = vap(i,j,s)+floor*1e-100*wg(i,j)[0];
                    else
                        mol.ice(i,j,s,k) = ice(i,j,s,k)+floor*1e-100*wg(i,j)[0];
                }
            }
        }
    }

}

namespace {

// Relative change of the ice (k < ngrains) and vapour (k = ngrains) of one
// species in the interior cells. vap / vap_0 are views of that species' vapour.
template<typename T>
__global__ void _relative_change_terms(GridRef g, Field3DConstRef<double> ice, Field3DConstRef<double> ice_0,
                                       Field3DConstRef<double> vap, Field3DConstRef<double> vap_0,
                                       double floor, FieldRef<T> wg, Field3DRef<double> terms) {

    int iidx = threadIdx.z + blockIdx.z*blockDim.z ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int kidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int istride = gridDim.z * blockDim.z ;
    int jstride = gridDim.y * blockDim.y ;
    int kstride = gridDim.x * blockDim.x ;

    int ngrains = ice.Nd ;

    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int k=kidx; k<=ngrains; k+=kstride) {
                double rho_floor = floor*wg(i,j)[0] ;
                double r  = k < ngrains ? ice(i,j,k)   : vap(i,j,0) ;
                double r0 = k < ngrains ? ice_0(i,j,k) : vap_0(i,j,0) ;
                r0 = max(r0, rho_floor) ;
                terms(i,j,k) = (max(r, rho_floor) - r0) / r0 ;
            }
        }
    }
}

/* _relative_change
 *
 * For each species, the mean relative change between (ice, vap) and
 * (ice_0, vap_0) over the interior cells and the ice sizes and vapour, i.e.
 *   sum |max(rho, floor) - max(rho_0, floor)| / max(rho_0, floor) / N ;
 * returns the largest over the species. The ghost cells and padding of the
 * terms are zeroed, so the whole buffer is summed.
 */
template<typename T>
double _relative_change(GridRef g, Field4DConstRef<double> ice, Field3DConstRef<double> vap,
                        Field4DConstRef<double> ice_0, Field3DConstRef<double> vap_0, double floor, FieldRef<T> wg) {

    int ngrains = ice.Nd ;

    Field3D<double> terms(g.NR + 2*g.Nghost, g.Nphi + 2*g.Nghost, ngrains+1) ;
    int size = (g.NR + 2*g.Nghost) * terms.stride_Zd ;
    (void) cudaMemset(terms.get().get(), 0, size*sizeof(double)) ;

    dim3 threads(32,4,2) ;
    dim3 blocks((ngrains+1 + 31)/32, (g.Nphi + 2*g.Nghost + 3)/4, (g.NR + 2*g.Nghost + 1)/2) ;

    double change = 0 ;
    for (int s=0; s<ice.Ns; s++) {
        _relative_change_terms<T><<<blocks, threads>>>(g, ice.species(s), ice_0.species(s),
                                                       Field3DConstRef<double>(vap, s, 1), Field3DConstRef<double>(vap_0, s, 1),
                                                       floor, wg, terms) ;
        check_CUDA_errors("_relative_change_terms") ;

        double sum = Reduction::sum_abs(terms.get(), size) ;
        change = std::max(change, sum / ((double)g.NR * g.Nphi * (ngrains+1))) ;
    }
    return change ;
}

} // namespace

__global__ void _calc_drhovdt(GridRef g, Field3DRef<double> drhovdt, Field3DConstRef<double> vap, Field3DConstRef<double> vap_0, double dt) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    // Interior cells only: vap / vap_0 are not set in the ghost cells (where
    // drhovdt stays zero)
    for (int i=iidx+g.Nghost; i<g.NR+g.Nghost; i+=istride) {
        for (int j=jidx+g.Nghost; j<g.Nphi+g.Nghost; j+=jstride) {
            for (int s=0; s<vap.Nd; s++)
                drhovdt(i,j,s) = (vap(i,j,s)-vap_0(i,j,s))/dt;
        }
    }
}

__global__ void _floor_above_phdiss(GridRef g, FieldRef<Prims> wg, MoleculesRef mol, PhotoDissHeights h, double _floor) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            for (int s=0; s<mol.Ns; s++) {
                if (g.Zc(i,j) > h.h[s][i] || h.h[s][i] == g.Zc(i,g.Nghost)) {
                    mol.vap(i,j,s) = 1e-100*_floor*wg(i,j).rho ;
                }
            }
        }
    }
}

__global__ void _compute_mu(GridRef g, FieldRef<Prims> wg, MoleculesRef mol, FieldRef<double> mu, double mu_HHe) {

    // Calculates mean molecular weight

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            double rho_tot = mol.vap_total(i,j) + wg(i,j).rho ;
            double inv_mu = 0, f_vap = 0 ;
            for (int s=0; s<mol.Ns; s++) {
                double f_v = mol.vap(i,j,s) / rho_tot;
                inv_mu += f_v/(mol.species[s].m_mol/m_H) ;
                f_vap += f_v ;
            }
            mu(i,j) = 1./(inv_mu + (1.-f_vap)/mu_HHe);
        }
    }
}


IceVapChem::IceVapChem(const Grid& g, const Field<double>& T, WavelengthBinner& bins, const Field3D<double>& J, Field3D<Prims>& W_dust, Field<Prims>& W_gas, SizeGridIce& sizes,
                       Molecules& mol, CudaArray<double>& h_phdiss, Field<double>& F_UV, Field<double>& mu, double mu_HHe, double floor, double N_s) :
    _g(g), _T(T), _J(J), _W(W_dust),  _Wg(W_gas), _sizes(sizes), _mol(mol), _F_UV(F_UV), _mu(mu), _mu_HHe(mu_HHe), _floor(floor), _bins(bins),
    _Jbin_idx(0), _drhovdt(create_field3D<double>(g, mol.num_species())), N_s(N_s)
{
    if (mol.num_dust() != W_dust.Nd)
        throw std::invalid_argument("IceVapChem: the molecules must have the number of grain sizes of the dust") ;
    if (!sizes.ice_densities().valid_for(mol.num_species()))
        throw std::invalid_argument("IceVapChem: the size grid needs one ice density, or one per species") ;

    for (int s=0; s<MAX_ICE_SPECIES; s++)
        _h_phdiss.h[s] = h_phdiss.get() ;

    for (int i=0; i<bins.num_bands; i++) {
        if (bins.bands[i] < 0.2) {
            _Jbin_idx = i+1;
        }
    }
    set_all(_g, _drhovdt, 0.);
}

void IceVapChem::imp_update(double dt, double& dt_chem) {

    int Ns = _mol.num_species(), Nd = _W.Nd ;
    MoleculesRef mol(_mol) ;

    dim3 threads(32,16,1) ;
    dim3 blocks((_g.NR + 2*_g.Nghost+31)/32,(_g.Nphi + 2*_g.Nghost+15)/16,1) ;

    // 3D kernels: grain size (contiguous in memory) on x; the grain sizes and
    // the vapour (blocks2), the grain sizes (blocks3), or all species and sizes (blocks4)
    dim3 threads2(32,4,2) ;
    dim3 blocks2((Nd+1 + 31)/32,(_g.Nphi + 2*_g.Nghost+3)/4,(_g.NR + 2*_g.Nghost+1)/2) ;
    dim3 blocks3((Nd + 31)/32,(_g.Nphi + 2*_g.Nghost+3)/4,(_g.NR + 2*_g.Nghost+1)/2) ;
    dim3 blocks4((Ns*Nd + 31)/32,(_g.Nphi + 2*_g.Nghost+3)/4,(_g.NR + 2*_g.Nghost+1)/2) ;
    dim3 blocks_v((Ns + 31)/32,(_g.Nphi + 2*_g.Nghost+3)/4,(_g.NR + 2*_g.Nghost+1)/2) ;

    // Current, initial and previous iterate
    Field4D<double> ice = create_field4D<double>(_g, Ns, Nd), ice_0 = create_field4D<double>(_g, Ns, Nd), ice_1 = create_field4D<double>(_g, Ns, Nd) ;
    Field3D<double> vap = create_field3D<double>(_g, Ns), vap_0 = create_field3D<double>(_g, Ns), vap_1 = create_field3D<double>(_g, Ns) ;
    Field3D<Prims> W_nofloor = create_field3D<Prims>(_g, Nd);

    _floor_above_phdiss<<<blocks,threads>>>(_g, _Wg, mol, _h_phdiss, _floor);

    // Temporaries for the implicit update
    Field3D<double> area = create_field3D<double>(_g, Nd);
    Field4D<double> R_ads = create_field4D<double>(_g, Ns, Nd);
    Field4D<double> R_des = create_field4D<double>(_g, Ns, Nd);
    Field4D<double> A_terms = create_field4D<double>(_g, Ns, Nd);
    Field4D<double> B_terms = create_field4D<double>(_g, Ns, Nd);
    Field<double> area_tot = create_field<double>(_g);
    Field3D<double> A_sum = create_field3D<double>(_g, Ns);
    Field3D<double> B_sum = create_field3D<double>(_g, Ns);

    copy_initial_values<<<blocks2, threads2>>>(_g, ice, vap, mol, Field3DRef<Prims>(W_nofloor), _W, _Wg, _floor) ;
    _copy_rhos<<<blocks4,threads2>>>(_g, ice.flat(), ice_0.flat());
    _copy_rhos<<<blocks_v,threads2>>>(_g, vap, vap_0);

    int it = 0;
    double err_tot= 1;

    while (err_tot > 1e-5) {

        _copy_rhos<<<blocks4,threads2>>>(_g, ice.flat(), ice_1.flat());
        _copy_rhos<<<blocks_v,threads2>>>(_g, vap, vap_1);

        // Implicit update (see _area_terms): per-species rates and sums over sizes,
        // then the vapour and the ice
        _area_terms<<<blocks3,threads2>>>(_g, Field3DRef<Prims>(W_nofloor), _sizes.grain_props, _sizes.grain_masses(), area);
        Reduction::sum_species(_g, area, area_tot);

        _rates<<<blocks4,threads2>>>(_g, Field3DRef<Prims>(W_nofloor), _Wg, _T, _J, _sizes.grain_props, _sizes.grain_masses(), N_s, mol, _mantle,
                                     ice, ice_0, _F_UV, _Jbin_idx, _bins.bands.get(), area_tot, dt, R_ads, R_des, A_terms, B_terms);
        Reduction::sum_species(_g, A_terms, A_sum);
        Reduction::sum_species(_g, B_terms, B_sum);

        _update_vapour<<<blocks,threads>>>(_g, vap, vap_0, A_sum, B_sum);
        _update_ice<<<blocks4,threads2>>>(_g, ice, ice_0, vap, R_ads, R_des, dt);

        err_tot = _relative_change(_g, ice, vap, ice_1, vap_1, _floor, _Wg);

        it++;
        _update_sizegrid<<<blocks3,threads2>>>(_g, _sizes.grain_props, density_view(_W), density_view(ice.flat()), _sizes.grain_masses(),
                                               _sizes.solid_density(), _sizes.ice_densities());
    }

    dt_chem = dt * 0.01/_relative_change(_g, ice, vap, ice_0, vap_0, _floor, _Wg);

    _calc_drhovdt<<<blocks,threads>>>(_g, _drhovdt, vap, vap_0, dt);

    copy_final_values<<<blocks2,threads2>>>(_g, ice, vap, mol, _floor, _Wg);

    _compute_mu<<<blocks,threads>>>(_g, _Wg, mol, _mu, _mu_HHe);
    check_CUDA_errors("IceVapChem::imp_update") ;
}

void IceVapChem::write_restart_file(std::filesystem::path dir, double t_chem, double dt_1percchem) {

    (void) cudaDeviceSynchronize() ;

    std::ofstream f(dir / ("mol_restart_params.dat"), std::ios::binary);

    f.write((char*) &t_chem, sizeof(double));
    f.write((char*) &dt_1percchem, sizeof(double));
    for (int i=0; i<_g.NR+2*_g.Nghost; i++) {
        for (int j=0; j<_g.Nphi+2*_g.Nghost; j++) {
            for (int s=0; s<_drhovdt.Nd; s++) {
                f.write((char*) &_drhovdt(i,j,s), sizeof(double));
            }
        }
    }
}

void IceVapChem::read_restart_file(std::filesystem::path dir, double& t_chem, double& dt_1percchem) {

    std::ifstream f(dir / ("mol_restart_params.dat"), std::ios::binary);
    if (!f)
        throw std::runtime_error("IceVapChem::read_restart_file: could not open mol_restart_params.dat") ;

    f.read((char*) &t_chem, sizeof(double));
    f.read((char*) &dt_1percchem, sizeof(double));
    for (int i=0; i<_g.NR+2*_g.Nghost; i++) {
        for (int j=0; j<_g.Nphi+2*_g.Nghost; j++) {
            for (int s=0; s<_drhovdt.Nd; s++) {
                f.read((char*) &_drhovdt(i,j,s), sizeof(double));
            }
        }
    }
    if (!f)
        throw std::runtime_error("IceVapChem::read_restart_file: mol_restart_params.dat is too short") ;
}

IceVapChem1D::IceVapChem1D(const Grid& g, const Field<double>& T, Field3D<Prims1D>& W_dust, Field<Prims1D>& W_gas, SizeGridIce& sizes,
                           Molecules& mol, double mu, double alpha, double GMstar, double floor, double N_s) :
    _g(g), _T(T), _W(W_dust),  _Wg(W_gas), _sizes(sizes), _mol(mol), _mu(mu), _alpha(alpha), _GMstar(GMstar), _floor(floor), N_s(N_s)
{
    if (mol.num_dust() != W_dust.Nd)
        throw std::invalid_argument("IceVapChem1D: the molecules must have the number of grain sizes of the dust") ;
    if (!sizes.ice_densities().valid_for(mol.num_species()))
        throw std::invalid_argument("IceVapChem1D: the size grid needs one ice density, or one per species") ;
}

void IceVapChem1D::imp_update(double dt, double& dt_chem) {

    int Ns = _mol.num_species(), Nd = _W.Nd ;
    MoleculesRef mol(_mol) ;

    size_t threads = 512;
    size_t blocks = (_g.NR + 2*_g.Nghost+511)/512 ;

    // 3D kernels: grain size (contiguous in memory) on x
    dim3 threads2(32,1,32) ;
    dim3 blocks2((Nd+1 + 31)/32,(_g.Nphi + 2*_g.Nghost),(_g.NR + 2*_g.Nghost+31)/32) ;
    dim3 blocks3((Nd + 31)/32,(_g.Nphi + 2*_g.Nghost),(_g.NR + 2*_g.Nghost+31)/32) ;
    dim3 blocks4((Ns*Nd + 31)/32,(_g.Nphi + 2*_g.Nghost),(_g.NR + 2*_g.Nghost+31)/32) ;
    dim3 blocks_v((Ns + 31)/32,(_g.Nphi + 2*_g.Nghost),(_g.NR + 2*_g.Nghost+31)/32) ;

    // Current, initial and previous iterate
    Field4D<double> ice = create_field4D<double>(_g, Ns, Nd), ice_0 = create_field4D<double>(_g, Ns, Nd), ice_1 = create_field4D<double>(_g, Ns, Nd) ;
    Field3D<double> vap = create_field3D<double>(_g, Ns), vap_0 = create_field3D<double>(_g, Ns), vap_1 = create_field3D<double>(_g, Ns) ;
    Field3D<Prims1D> W_nofloor = create_field3D<Prims1D>(_g, Nd);

    copy_initial_values<<<blocks2, threads2>>>(_g, ice, vap, mol, Field3DRef<Prims1D>(W_nofloor), _W, _Wg, _floor) ;
    _copy_rhos<<<blocks4,threads2>>>(_g, ice.flat(), ice_0.flat());
    _copy_rhos<<<blocks_v,threads2>>>(_g, vap, vap_0);

    int it = 0;
    double err_tot= 1;

    while (err_tot > 1e-5) {

        _copy_rhos<<<blocks4,threads2>>>(_g, ice.flat(), ice_1.flat());
        _copy_rhos<<<blocks_v,threads2>>>(_g, vap, vap_1);

        _implicit_update<<<blocks,threads>>>(_g, Field3DRef<Prims1D>(W_nofloor), _Wg, _T, _sizes.grain_props, _sizes.grain_masses(), N_s, mol, _mantle,
                                             ice, vap, ice_0, vap_0, _mu, _GMstar, dt);

        err_tot = _relative_change(_g, ice, vap, ice_1, vap_1, _floor, _Wg);

        it++;
        _update_sizegrid<<<blocks3,threads2>>>(_g, _sizes.grain_props, density_view(_W), density_view(ice.flat()), _sizes.grain_masses(),
                                               _sizes.solid_density(), _sizes.ice_densities());
        cudaDeviceSynchronize();
    }
    dt_chem = dt * 0.01/_relative_change(_g, ice, vap, ice_0, vap_0, _floor, _Wg);

    copy_final_values<<<blocks2,threads2>>>(_g, ice, vap, mol, _floor, _Wg);
    check_CUDA_errors("IceVapChem1D::imp_update") ;
}

void SizeGridIce::launch_update_sizegrid(DensityView rho_dust, DensityView rho_ice) {

    (void) num_ice_species(rho_dust, rho_ice, _rho_m_ice) ;  // Checks the layout

    dim3 threads3(32,4,2) ;  // grain size (contiguous in memory) on x
    dim3 blocks3((rho_dust.Nd + 31)/32,(_g.Nphi + 2*_g.Nghost+3)/4,(_g.NR + 2*_g.Nghost+1)/2) ;

    _update_sizegrid<<<blocks3,threads3>>>(_g, grain_props, rho_dust, rho_ice,
                                            grain_masses(), solid_density(), _rho_m_ice);
    cudaDeviceSynchronize();
}

void SizeGridIce::_update_sizes(const Field<Prims>& /*Wg*/, DensityView rho_dust, DensityView rho_ice) {
    launch_update_sizegrid(rho_dust, rho_ice);
}

void SizeGridIce::_update_sizes(const Field<Prims1D>& /*Wg*/, DensityView rho_dust, DensityView rho_ice) {
    launch_update_sizegrid(rho_dust, rho_ice);
}

// DensityView construction (see density_view.h). get_rho on the first
// element gives the address of the first density; nothing is read.

template<typename T>
static DensityView make_density_view(Field3DRef<T> f) {
    static_assert(std::is_same<decltype(get_rho(*f.get())), double&>::value,
                  "DensityView requires the density to be stored as a double") ;
    return DensityView{reinterpret_cast<char*>(&get_rho(*f.get())), sizeof(T), f.Nd, f.stride_Zd, f.stride_d} ;
}

DensityView density_view(Field3DRef<double> f)  { return make_density_view(f) ; }
DensityView density_view(Field3DRef<Prims> f)   { return make_density_view(f) ; }
DensityView density_view(Field3DRef<Prims1D> f) { return make_density_view(f) ; }
DensityView density_view(Field3DRef<Quants> f)  { return make_density_view(f) ; }



// Latent heat calculation

struct LatentHeats {
    double L[MAX_ICE_SPECIES] ;
} ;

__global__ void add_latent_heating_device(GridRef g, LatentHeats L, Field3DConstRef<double> drhovdt, FieldRef<double> heating) {

    int iidx = threadIdx.x + blockIdx.x*blockDim.x ;
    int jidx = threadIdx.y + blockIdx.y*blockDim.y ;
    int istride = gridDim.x * blockDim.x ;
    int jstride = gridDim.y * blockDim.y ;

    for (int i=iidx; i<g.NR+2*g.Nghost; i+=istride) {
        for (int j=jidx; j<g.Nphi+2*g.Nghost; j+=jstride) {
            double q = 0 ;
            for (int s=0; s<drhovdt.Nd; s++)
                q += drhovdt(i,j,s) * L.L[s] ;
            heating(i,j) -= q;
        }
    }
}

/**
 * Latent heating calculation following https://arxiv.org/pdf/2502.08936
 */
void IceVapChem::add_latent_heating(Field<double>& heating) {

    LatentHeats L ;
    for (int s=0; s<_mol.num_species(); s++)
        L.L[s] = _mol.species(s).L_latent ;

    dim3 threads(32,16,1) ;
    dim3 blocks((_g.NR + 2*_g.Nghost+31)/32,(_g.Nphi + 2*_g.Nghost+15)/16,1) ;

    add_latent_heating_device<<<blocks, threads>>>(_g, L, _drhovdt, heating) ;
}

void IceVapChem::add_latent_heating(double L_latent, Field<double>& heating) {

    LatentHeats L ;
    for (int s=0; s<_mol.num_species(); s++)
        L.L[s] = L_latent ;

    dim3 threads(32,16,1) ;
    dim3 blocks((_g.NR + 2*_g.Nghost+31)/32,(_g.Nphi + 2*_g.Nghost+15)/16,1) ;

    add_latent_heating_device<<<blocks, threads>>>(_g, L, _drhovdt, heating) ;
}
