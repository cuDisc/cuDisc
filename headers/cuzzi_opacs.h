#ifndef _CUDISC_CUZZI_OPACS_H_
#define _CUDISC_CUZZI_OPACS_H_

#include <iostream>
#include <fstream>
#include <field.h>
#include <string>
#include <cmath>
#include <vector>
#include <array>
#include "cuda_array.h"
#include "icevapour.h"
#include "interpolate.h"
#include "constants.h"
#include "coagulation/size_grid.h"
#include "dustdynamics.h"

struct RefIndx {
    double n, k;
};

struct Comp {
    double dens, mf;
    CudaArray<RefIndx> opt;
};

struct CompRef {
    double dens, mf;
    RefIndx* opt;
    CompRef(Comp& comp) : dens(comp.dens), mf(comp.mf), opt(comp.opt.get()) {}
};

// Optical constants and density of one ice species, for mixing the ice
// species separately (see CuzziOpacs::set_ice_components)
struct IceOptRef {
    double dens;
    RefIndx* opt;
};

struct IceOptComps {
    int n = 0;   // 0: all ice species are mixed as the last component of the mix
    IceOptRef c[MAX_ICE_SPECIES];
};

// class GrainComp {

//     public:
//         int n_comp; 

//         GrainComp(int n_comp, )

// }

class CuzziComp {
    public:
        Comp ice, sil, FeS, Fe, org;
        int n_comp = 5;
        
        CuzziComp() {};

        CuzziComp(int n_lam, double* lam);

        inline __host__ __device__ Comp& operator[](int i) {
            if (i==0) { return ice; } 
            if (i==1) { return sil; }
            if (i==2) { return FeS; }
            if (i==3) { return Fe; }
            return org;
        } ;
};

class DSHARPComp {
    public:
        Comp ice, sil, FeS, org;
        int n_comp = 4;
        
        DSHARPComp() {};

        DSHARPComp(int n_lam, double* lam);

        inline __host__ __device__ Comp& operator[](int i) {
            if (i==0) { return org; } 
            if (i==1) { return sil; }
            if (i==2) { return FeS; }
            return ice;
        } ;
};

class DSHARPCompRef {
    public:
        CompRef ice, sil, FeS, org;
        int n_comp = 4;
        
        DSHARPCompRef(DSHARPComp& comp) : ice(comp.ice), sil(comp.sil), FeS(comp.FeS), org(comp.org) {};

        inline __host__ __device__ CompRef& operator[](int i) {
            if (i==0) { return org; } 
            if (i==1) { return sil; }
            if (i==2) { return FeS; }
            return ice;
        } ;
};

class DSHARPwCOComp {
    public:
        Comp ice, sil, FeS, org, CO;
        int n_comp = 5;
        
        DSHARPwCOComp() {};

        DSHARPwCOComp(int n_lam, double* lam);

        inline __host__ __device__ Comp& operator[](int i) {
            if (i==0) { return ice; } 
            if (i==1) { return sil; }
            if (i==2) { return FeS; }
            if (i==3) { return org; }
            return CO;
        } ;
};

class DSHARPwCOCompRef {
    public:
        CompRef ice, sil, FeS, org, CO;
        int n_comp = 5;
        
        DSHARPwCOCompRef(DSHARPwCOComp& comp) : ice(comp.ice), sil(comp.sil), FeS(comp.FeS), org(comp.org), CO(comp.CO) {};

        inline __host__ __device__ CompRef& operator[](int i) {
            if (i==0) { return ice; } 
            if (i==1) { return sil; }
            if (i==2) { return FeS; }
            if (i==3) { return org; }
            return CO;
        } ;
};

template<class CompMix>
class CuzziOpacs {

    // arrays are indexed as (a,lam) for (i,j)

    public:
        int n_a;
        int n_lam;
        CompMix comp; 
        double por = 0.;

        CuzziOpacs() {};

        CuzziOpacs(int _n_a, int _n_lam, double lam_min, double lam_max);

        CuzziOpacs(SizeGrid& sizes, int _n_lam) : n_a(sizes.size()), n_lam(_n_lam) {
            
            for (int i=0; i<n_a; i++) {
                a_ptr[i] = static_cast<double>(std::pow(3./4./M_PI*sizes.centre_mass(i)/sizes.solid_density(), 1./3.)); 
            }
            lam_ptr = make_CudaArray<double>(n_lam);
            k_abs_ptr = make_CudaArray<double>(n_a*n_lam);
            k_sca_ptr = make_CudaArray<double>(n_a*n_lam);
            k_abs_g_ptr = make_CudaArray<double>(n_lam);
            k_sca_g_ptr = make_CudaArray<double>(n_lam);
            g_ptr = make_CudaArray<double>(n_a*n_lam);

        } 

        void set_porosity(double _por) {
            por = _por;
        }

        /* Ice composition used by calculate_total_rhokappa.
         *
         * By default all the ice (of every species) is mixed as the last
         * component of the mix, with its mass fraction set by the total ice.
         * set_ice_components instead mixes the ice of each species s with
         * the optical constants and density of ices[s] (in the order of the
         * species in Molecules), replacing the last component of the mix. The
         * Comps must outlive the opacities (e.g. use members of comp).
         * set_ice_components({}) goes back to the default.
         */
        void set_ice_components(const std::vector<Comp*>& ices) {
            if (ices.size() > MAX_ICE_SPECIES)
                throw std::invalid_argument("CuzziOpacs::set_ice_components: too many ice species") ;
            _ices.n = (int) ices.size() ;
            for (int s=0; s<_ices.n; s++)
                _ices.c[s] = IceOptRef{ices[s]->dens, ices[s]->opt.get()} ;
        }

        // The ice components for the species of mol
        IceOptComps ice_components(const Molecules& mol) const {
            if (_ices.n > 0 && _ices.n != mol.num_species())
                throw std::invalid_argument("CuzziOpacs: the number of ice components (set_ice_components) "
                                            "does not match the number of ice species") ;
            return _ices ;
        }

        void calc_opacs(SizeGrid& sizes, double por=0.);
        void calc_mie_opacs(SizeGrid& sizes, double por=0.);
        
        double k_abs(int i, int j) const {
            return k_abs_ptr[i*n_lam + j];
        }
        double k_sca(int i, int j) const {
            return k_sca_ptr[i*n_lam + j];
        }
        double k_abs_g(int j) const {
            return k_abs_g_ptr[j];
        }
        double k_sca_g(int j) const {
            return k_sca_g_ptr[j];
        }
        double a(int i) const {
            return a_ptr[i];
        }
        double lam(int i) const {
            return lam_ptr[i];
        }
        double g(int i, int j) const {
            return g_ptr[i*n_lam + j];
        }

        double* k_abs() {
            return k_abs_ptr.get();
        }
        double* k_sca() {
            return k_sca_ptr.get();
        }
        double* a() {
            return a_ptr.get();
        }
        double* lam() {
            return lam_ptr.get();
        }
        double* g() {
            return g_ptr.get();
        }

        void set_k_g_min_grain(double fac) {

            for (int i=0; i<n_lam; i++) { 
                k_abs_g_ptr[i] = fac*k_abs_ptr[i];
                k_sca_g_ptr[i] = fac*k_sca_ptr[i];
            }

        }

        void write_interp(std::filesystem::path filename) const; 

    private:
        IceOptComps _ices;
        std::string _filename;
        CudaArray<double> a_ptr;
        CudaArray<double> lam_ptr;
        CudaArray<double> k_abs_ptr;
        CudaArray<double> k_sca_ptr;
        CudaArray<double> k_abs_g_ptr;
        CudaArray<double> k_sca_g_ptr;
        CudaArray<double> g_ptr;

        // friend class CuzziOpacsRef<CompMix>;
} ;

// template<class CompMix>
// class CuzziOpacsRef {
//     public:
//         int n_a;
//         int n_lam;
//         CompMix comp; 
//         double por;

//         CuzziOpacsRef(CuzziOpacs<CompMix>& opac) : 
//             n_a(opac.n_a), n_lam(opac.n_lam), comp(opac.comp), por(opac.por), a_ptr(opac.a_ptr.get()),
//             lam_ptr(opac.lam_ptr.get()), k_abs_ptr(opac.k_abs_ptr.get()), k_sca_ptr(opac.k_sca_ptr.get()),
//             k_abs_g_ptr(opac.k_abs_g_ptr.get()), k_sca_g_ptr(opac.k_sca_g_ptr.get())
//             {} ;

//         __host__ __device__ 
//         double k_abs(int i, int j) const {
//             return k_abs_ptr[i*n_lam + j];
//         }
//         __host__ __device__ 
//         double k_sca(int i, int j) const {
//             return k_sca_ptr[i*n_lam + j];
//         }
//         __host__ __device__ 
//         double k_abs_g(int j) const {
//             return k_abs_g_ptr[j];
//         }
//         __host__ __device__ 
//         double k_sca_g(int j) const {
//             return k_sca_g_ptr[j];
//         }
//         __host__ __device__ 
//         double a(int i) const {
//             return a_ptr[i];
//         }
//         __host__ __device__ 
//         double lam(int i) const {
//             return lam_ptr[i];
//         }
//         __host__ __device__ 
//         double* k_abs() {
//             return k_abs_ptr;
//         }
//         __host__ __device__ 
//         double* k_sca() {
//             return k_sca_ptr;
//         }
//         __host__ __device__ 
//         double* a() {
//             return a_ptr;
//         }
//         __host__ __device__ 
//         double* lam() {
//             return lam_ptr;
//         }
     
//     private:
//         double* a_ptr;
//         double* lam_ptr;
//         double* k_abs_ptr;
//         double* k_sca_ptr;
//         double* k_abs_g_ptr;
//         double* k_sca_g_ptr;
// } ;

// template<typename T>
void calculate_total_rhokappa(Grid& g, SizeGrid& sizes, Field3D<Prims>& qd, Field<Prims>& wg, Field<double>& rho_tot, CuzziOpacs<DSHARPwCOComp>& opacs,
                                    Field3D<double>& rhokappa_abs, Field3D<double>& rhokappa_sca, Molecules& mol);
void calculate_total_rhokappa(Grid& g, SizeGrid& sizes, Field3D<Prims>& qd, Field<Prims>& wg, Field<double>& rho_tot, CuzziOpacs<DSHARPComp>& opacs,
                                    Field3D<double>& rhokappa_abs, Field3D<double>& rhokappa_sca, Molecules& mol);
void calculate_total_rhokappa(Grid& g, Grid& g_in, SizeGrid& sizes, Field3D<double>& rho_d, Field<Prims>& wg, Field<double>& rho_tot, CuzziOpacs<DSHARPwCOComp>& opacs,
                                    Field3D<double>& rhokappa_abs, Field3D<double>& rhokappa_sca, Molecules& mol);
void calculate_total_rhokappa(Grid& g, Grid& g_in, SizeGrid& sizes, Field3D<double>& rho_d, Field<Prims>& wg, Field<double>& rho_tot, CuzziOpacs<DSHARPComp>& opacs,
                                    Field3D<double>& rhokappa_abs, Field3D<double>& rhokappa_sca, Molecules& mol);

// class CuzziOpacs<DSHARPComp>;


#endif//_CUDISC_CUZZI_OPACS_H_