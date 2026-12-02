
#ifndef _CUDISC_DUSTDYNAMICS_H_
#define _CUDISC_DUSTDYNAMICS_H_

#include "cuda_array.h"
#include "field.h"
#include "flags.h"
#include "grid.h"
#include "utils.h"
#include "density_view.h"
#include <memory>
#include <fstream>

class SourcesBase ; 
class Molecules ;
class SizeGrid ;

struct Quants {
    double rho, mom_R, amom_phi, mom_Z;

    inline __host__ __device__ double& operator[](int i) {
        if (i==0) { return rho; } 
        if (i==1) { return mom_R; } 
        if (i==2) { return amom_phi; } 
        return mom_Z; 
    } ;
} ;

struct Prims {
    double rho, v_R, v_phi, v_Z;

    inline __host__ __device__ double& operator[](int i) {
        if (i==0) { return rho; } 
        if (i==1) { return v_R; } 
        if (i==2) { return v_phi; } 
        return v_Z; 
    } ;

    inline __host__ __device__ const double& operator[](int i) const {
        if (i==0) { return rho; }
        if (i==1) { return v_R; }
        if (i==2) { return v_phi; }
        return v_Z;
    } ;

} ;

inline __host__ __device__ double get_rho(const Prims& w) { return w.rho ; }
inline __host__ __device__ double& get_rho(Prims& w) { return w.rho ; }
inline __host__ __device__ double get_rho(const Quants& q) { return q.rho ; }
inline __host__ __device__ double& get_rho(Quants& q) { return q.rho ; }

__global__
void _set_boundaries(GridRef g, Field3DRef<Prims> w, int bound, bool radial) ;

// Fill the dust ghost cells: the vertical boundaries, then the radial ones
void set_dust_boundaries(GridRef g, Field3DRef<Prims> w, int bound, dim3 blocks, dim3 threads) ;

class DustDynamics {

    public:

        DustDynamics(Field3D<double>& D, const Field<double>& cs, SourcesBase& sources, double CFL_adv=0.4, double CFL_diff=0.1, double floor=1.e-40, double gas_floor=1.e-30) : 
               _DoDiffusion(true), _CFL_adv(CFL_adv), _CFL_diff(CFL_diff), _floor(floor), _gas_floor(gas_floor), _D(D), _cs(cs), _sources(sources)
            {};
        
        void disable_diffusion() {
            _DoDiffusion = false ;
        } ;

        void set_diffusion_parameter(Field3D<double>& D) {
            _DoDiffusion = true;
            _D = D;
        }

        void set_CFL_adv(double cfl) {
            _CFL_adv = cfl;
        }

        void set_CFL_diff(double cfl) {
            _CFL_diff = cfl;
        }

        void set_boundaries(int flag) {
            _boundary = flag ;
        }
        int get_boundaries() const {
        return _boundary ;
        }

        void compute_gas_floor_height(Grid& g, Field<Prims>& w_gas, CudaArray<double>& h) const;

        void floor_above(Grid&g, Field3D<Prims>& w_dust, Field<Prims>& w_gas, CudaArray<double>& h) const;

        void reinitialize_active(Grid& g, const Field3D<Prims>& w_dust,
                     const Field<Prims>& w_gas);
        void enforce_floor_for_inactive(Grid& g, Field3D<Prims>& w_dust, const Field<Prims>& w_gas) const;

        void operator() (Grid& g, Field3D<Prims>& w_dust, const Field<Prims>& w_gas, double dt) ;
        void operator() (Grid& g, Field3D<Prims>& w_dust, const Field<Prims>& w_gas, double dt, Molecules& mol, SizeGrid& sizes) ;

        double get_CFL_limit(const Grid& g, const Field3D<Prims>& w, const Field<Prims>& w_gas) ;
        double get_CFL_limit(const Grid& g, const Field3D<Prims>& w, const Field<Prims>& w_gas, Molecules& mol) ;
        double get_CFL_limit_debug(const Grid& g, const Field3D<Prims>& w, const Field<Prims>& w_gas);

        void write_active(const Grid& g, std::filesystem::path dir) {
            std::ofstream f(dir / ("active_restart.dat"), std::ios::binary);

            bool has_vap = (bool) _active_vap;
            f.write((char*) &has_vap, sizeof(bool));

            for (int i=0; i<g.NR+2*g.Nghost; i++) {
                for (int j=0; j<g.Nphi+2*g.Nghost; j++) {
                    if (has_vap) {
                        for (int s=0; s<(*_active_vap).Nd; s++)
                            f.write((char*) &(*_active_vap)(i,j,s), sizeof(int));
                    }
                    for (int k=0; k<(*_active).Nd; k++) {
                        f.write((char*) &(*_active)(i,j,k), sizeof(int));
                    }
                }
            }

            f.close();
        }

        void read_active(const Grid& g, std::filesystem::path dir) {

            if (!_active) {
                _active = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                          g.Nphi+2*g.Nghost,
                                                          _D.Nd);
            }

            std::filesystem::path file = dir / ("active_restart.dat") ;
            std::ifstream f(file, std::ios::binary);

            bool has_vap = false;
            f.read((char*) &has_vap, sizeof(bool));

            // The number of vapour species follows from the file size
            int n_vap = 0 ;
            if (has_vap) {
                std::size_t n_cell = (std::size_t)(g.NR+2*g.Nghost) * (g.Nphi+2*g.Nghost) ;
                n_vap = (int)((std::filesystem::file_size(file) - sizeof(bool)) / (sizeof(int)*n_cell)) - (*_active).Nd ;

                if (!_active_vap || (*_active_vap).Nd != n_vap)
                    _active_vap = std::make_unique<Field3D<int>>(g.NR+2*g.Nghost,
                                                                 g.Nphi+2*g.Nghost,
                                                                 n_vap);
            }

            for (int i=0; i<g.NR+2*g.Nghost; i++) {
                for (int j=0; j<g.Nphi+2*g.Nghost; j++) {
                    for (int s=0; s<n_vap; s++) {
                        f.read((char*) &(*_active_vap)(i,j,s), sizeof(int));
                    }
                    for (int k=0; k<(*_active).Nd; k++) {
                        f.read((char*) &(*_active)(i,j,k), sizeof(int));
                    }
                }
            }
            f.close();
        }

    private:
        // Fill the ghost cells of w and compute the donor-cell (van_leer=false)
        // or Van Leer fluxes, masked at the boundaries and inactive cells.
        //
        // D and active are indexed by entry k % D.Nd and k % active.Nd, so one
        // call covers every species of a tracer: the ice (Field4D::flat(), with
        // the dust's D and active) or the vapours (with a 1-wide view of D).
        void compute_fluxes(
            Grid& g, Field3DRef<Prims> w, const Field<Prims>& w_gas,
            Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ,
            Field3DConstRef<double> D, Field3DConstRef<int> active, bool van_leer) ;

        // Quants and source update
        void update_quants_and_sources(Grid& g, Field3D<Prims>& w, Field3D<Quants>& q_mids, Field3D<Quants>& q, const Field<Prims>& w_gas,
            double dt, Field3D<Quants>& fluxR, Field3D<Quants>& fluxZ,
            Field3D<int>& active) ;

        // Quants update without sources (for tracers that move with the gas)
        void update_quants(Grid& g, Field3DRef<Prims> w, Field3DRef<Quants> q_mids, Field3DRef<Quants> q, const Field<Prims>& w_gas,
            double dt, Field3DRef<Quants> fluxR, Field3DRef<Quants> fluxZ) ;

        // Creates and initialises _active if needed (or always, if reinit)
        Field3D<int>& ensure_active(const Grid& g, const Field3D<Prims>& w_dust,
                                    const Field<Prims>& w_gas, bool reinit=false) const ;

        // Creates _active_vap (one entry per vapour species) if needed
        Field3D<int>& ensure_active_vap(const Grid& g, Molecules& mol, const Field<Prims>& w_gas) ;

        // Time step limit, including the vapour if active_vap is given. debug
        // prints where the limit is set (without the radial scan).
        double CFL_limit(const Grid& g, const Field3D<Prims>& w, const Field<Prims>& w_gas,
                         const Field3D<int>* active_vap, bool debug) ;


        bool _DoDiffusion = true ;
        double _CFL_adv;
        double _CFL_diff;
        double _floor;
        double _gas_floor;
        Field3DRef<double> _D;
        FieldConstRef<double> _cs;
        SourcesBase& _sources;
        mutable std::unique_ptr<Field3D<int>> _active;
        mutable std::unique_ptr<Field3D<int>> _active_vap;

        int _boundary = BoundaryFlags::open_R_inner | BoundaryFlags::open_R_outer;

} ;


#endif
